"""Plain TCP forwarder: LISTEN_HOST LISTEN_PORT -> TARGET_HOST TARGET_PORT.

Lets task containers on the isolated bridge network reach the Claude bridge, which listens on
127.0.0.1:19037 only. No parsing or rewriting; bytes are copied both ways.
"""
import asyncio
import os
import socket
import sys


HALF_CLOSE_TIMEOUT = float(os.environ.get("FORWARD_HALF_CLOSE_TIMEOUT", "10.0"))
MAX_CONNECTIONS = int(os.environ.get("FORWARD_MAX_CONNECTIONS", "4096"))


def raise_nofile_limit(target=65535):
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        limit = target if hard == resource.RLIM_INFINITY else min(target, hard)
        if soft != resource.RLIM_INFINITY and soft < limit:
            resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
    except (ImportError, OSError, ValueError):
        pass


def configure_socket(sock):
    if sock is None:
        return
    keepidle = getattr(socket, "TCP_KEEPIDLE", getattr(socket, "TCP_KEEPALIVE", None))
    options = (
        (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1),
        (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
        (socket.IPPROTO_TCP, keepidle, 60),
        (socket.IPPROTO_TCP, getattr(socket, "TCP_KEEPINTVL", None), 15),
        (socket.IPPROTO_TCP, getattr(socket, "TCP_KEEPCNT", None), 4),
    )
    for level, option, value in options:
        if option is not None:
            try:
                sock.setsockopt(level, option, value)
            except OSError:
                pass


async def pipe(reader, writer):
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except OSError:
        writer.close()
        return

    try:
        if writer.can_write_eof() and not writer.is_closing():
            writer.write_eof()
        elif not writer.is_closing():
            writer.close()
    except (OSError, RuntimeError):
        pass


async def wait_closed(writer):
    try:
        await asyncio.wait_for(writer.wait_closed(), timeout=5.0)
    except (asyncio.TimeoutError, OSError):
        transport = getattr(writer, "transport", None)
        if transport is not None:
            transport.abort()


async def handle(client_reader, client_writer, target_host, target_port):
    target_writer = None
    try:
        configure_socket(client_writer.get_extra_info("socket"))
        try:
            target_reader, target_writer = await asyncio.wait_for(
                asyncio.open_connection(target_host, target_port), timeout=10.0
            )
        except (OSError, asyncio.TimeoutError):
            return
        configure_socket(target_writer.get_extra_info("socket"))
        pipes = (
            asyncio.create_task(pipe(client_reader, target_writer)),
            asyncio.create_task(pipe(target_reader, client_writer)),
        )
        try:
            _, pending = await asyncio.wait(pipes, return_when=asyncio.FIRST_COMPLETED)
            if pending:
                await asyncio.wait(pending, timeout=HALF_CLOSE_TIMEOUT)
        finally:
            for task in pipes:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*pipes, return_exceptions=True)
    finally:
        writers = (client_writer,) if target_writer is None else (client_writer, target_writer)
        for writer in writers:
            writer.close()
        await asyncio.gather(*(wait_closed(writer) for writer in writers))


async def serve(listen_host, listen_port, target_host, target_port):
    active_connections = 0

    async def handler(client_reader, client_writer):
        nonlocal active_connections
        if active_connections >= MAX_CONNECTIONS:
            client_writer.close()
            return
        active_connections += 1
        try:
            await handle(client_reader, client_writer, target_host, target_port)
        finally:
            active_connections -= 1

    return await asyncio.start_server(handler, listen_host, listen_port, backlog=1024)


async def main(listen_host, listen_port, target_host, target_port):
    server = await serve(listen_host, listen_port, target_host, target_port)
    print(f'forwarding {listen_host}:{listen_port} -> {target_host}:{target_port}', flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    raise_nofile_limit(65535)
    asyncio.run(main(sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])))
