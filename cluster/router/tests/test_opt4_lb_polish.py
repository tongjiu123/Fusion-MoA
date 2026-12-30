from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import patch

from cluster.router import backup_router as router
from test_kv_pressure_upgrade import RouterConfigTestCase


class LoadBlendTests(unittest.TestCase):
    def setUp(self):
        self.peer = router.Peer("peer", "http://peer.test/v1", "http://bridge.test/v1",
                                load_url="http://peer.test/health")
        fetch = patch.object(self.peer, "_fetch_remote_load")
        self.fetch = fetch.start()
        self.addCleanup(fetch.stop)
        clock = patch.object(router.time, "monotonic", return_value=100.0)
        self.clock = clock.start()
        self.addCleanup(clock.stop)

    def enter(self, count):
        for _ in range(count):
            self.peer.enter()

    def leave(self, count):
        for _ in range(count):
            self.peer.leave()

    def refresh(self, remote):
        self.fetch.return_value = (None, remote)
        self.assertEqual(self.peer._remote_load(), remote)

    def assert_load(self, raw, effective=None):
        self.assertEqual(self.peer._blend(self.peer._remote_load()),
                         (raw, raw if effective is None else effective))

    def test_local_completions_drop_cached_load_immediately(self):
        self.enter(24)
        self.refresh(24.0)
        self.assert_load(24.0)

        self.leave(14)
        self.assert_load(10.0)
        self.fetch.assert_called_once_with()

    def test_external_load_is_kept_while_local_load_changes(self):
        self.enter(5)
        self.refresh(20.0)
        self.assert_load(20.0)

        self.enter(3)
        self.assert_load(23.0)
        self.leave(2)
        self.assert_load(21.0)

    def test_remote_sample_below_local_load_still_counts_local_burst(self):
        self.enter(10)
        self.refresh(0.0)
        self.assert_load(10.0)

        self.peer.enter(extra_weight=1.5)
        self.assert_load(11.0, 12.5)

    def test_refresh_uses_lower_local_count_when_requests_change_mid_fetch(self):
        for before, change, expected in ((5, self.enter, 23.0), (8, self.leave, 20.0)):
            with self.subTest(before=before, operation=change.__name__):
                self.enter(before)
                with ThreadPoolExecutor(max_workers=1) as executor:
                    def fetch():
                        executor.submit(change, 3).result(timeout=5)
                        return None, 20.0

                    self.fetch.side_effect = fetch
                    self.assert_load(expected)

                self.leave(8)
                self.clock.return_value += router.LOAD_TTL_SECONDS + router.LOAD_STALE_MAX_SECONDS + 1

    def test_mocked_remote_load_uses_the_original_local_floor(self):
        self.enter(5)
        self.peer.enter(extra_weight=1.5)
        for remote, raw in ((2.0, 6.0), (20.0, 20.0)):
            with self.subTest(remote=remote):
                with patch.object(self.peer, "_remote_load", return_value=remote):
                    self.assert_load(raw, raw + 1.5)
        self.fetch.assert_not_called()

    def test_custom_remote_value_does_not_use_cached_snapshot(self):
        self.enter(5)
        self.refresh(20.0)
        self.enter(2)
        self.assertEqual(self.peer._blend(10.0), (10.0, 10.0))

    def test_unreadable_refresh_clears_snapshot_and_returns_unknown(self):
        self.enter(5)
        self.refresh(20.0)
        self.clock.return_value += router.LOAD_TTL_SECONDS + router.LOAD_STALE_MAX_SECONDS + 1
        self.refresh(None)
        self.assertIsNone(self.peer._load_inflight)
        self.assert_load(None)


class AffinityHeadroomTests(RouterConfigTestCase):
    def test_default_headroom_spills_only_to_a_peer_with_a_free_slot(self):
        self.assertEqual(router.AFFINITY_SATURATION_HEADROOM, 1.0)
        config = self.make_config([{"name": "sticky"}, {"name": "alternate"}])
        sticky, alternate = config.fusion_peers
        for sticky_depth, alternate_depth, expected in (
            (24, 23, alternate),
            (24, 24, sticky),
            (25, 24, sticky),
        ):
            with self.subTest(sticky=sticky_depth, alternate=alternate_depth):
                sticky._health = {"max_active": 24}
                config.remember_peer("conversation", sticky.name)
                with patch.object(sticky, "_remote_load", return_value=float(sticky_depth)), \
                        patch.object(alternate, "_remote_load", return_value=float(alternate_depth)):
                    order, _ = config.peer_order("conversation")
                self.assertIs(order[0], expected)


if __name__ == "__main__":
    unittest.main()
