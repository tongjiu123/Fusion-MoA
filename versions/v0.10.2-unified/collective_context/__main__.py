"""``python -m collective_context`` runs the offline M2-C1 analysis CLI.

Same arguments as ``python -m collective_context.analysis``: ``attempt`` (one
attempt), ``matrix`` (block-aware aggregation of run roots) and ``reconstruct``
(same-state rebuild of all three expert views at each consult, zero GPU).
"""

from .analysis import main

raise SystemExit(main())
