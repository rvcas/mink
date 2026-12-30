//! Low-level non-blocking TCP and UDP socket primitives integrated with Mink's
//! [`crate::netpoller`] and M:N goroutine scheduler.
//!
//! All blocking I/O operations (`accept`, `connect`, `read`, `write`, `recv_from`, `send_to`)
//! use non-blocking OS sockets paired with `PollDesc` so blocked goroutines park off-stack
//! without tying up an `M` OS thread or stalling STW GC. Address resolution and `bind` wrap
//! [`crate::sched::SyscallGuard`] so DNS/kernel calls never stall GC either.

use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs, UdpSocket};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

use crate::netpoller::{self, PollDesc, PollError, RawPollFd};
use crate::sched::SyscallGuard;

#[cfg(unix)]
use std::os::unix::io::{AsRawFd, FromRawFd};

#[cfg(unix)]
#[inline]
fn raw_poll_fd<T: AsRawFd>(s: &T) -> RawPollFd {
    s.as_raw_fd()
}

#[cfg(not(unix))]
#[inline]
fn raw_poll_fd<T>(_s: &T) -> RawPollFd {
    0
}

/// Reads monotonic clock behind an opaque leaf boundary so Fat-LTO cannot inline
/// `clock_gettime` + `readnone` `__errno_location()` / `__error()` into migrating frames.
#[inline(never)]
fn monotonic_now() -> Instant {
    Instant::now()
}

/// Resolves all socket addresses behind an opaque leaf boundary so Fat-LTO cannot inline
/// `getaddrinfo` + `readnone` `__errno_location()` / `__error()` across `SyscallGuard::drop()`.
#[inline(never)]
fn resolve_socket_addrs(addr: &str) -> io::Result<Vec<SocketAddr>> {
    Ok(addr.to_socket_addrs()?.collect())
}

/// Resolves the first socket address behind an opaque leaf boundary for `MinkUdpSocket::send_to`.
#[inline(never)]
fn resolve_first_socket_addr(addr: &str) -> io::Result<SocketAddr> {
    addr.to_socket_addrs()?.next().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "could not resolve target address",
        )
    })
}

#[inline(never)]
fn std_tcp_listener_bind(addr: &str) -> io::Result<TcpListener> {
    TcpListener::bind(addr)
}

#[inline(never)]
fn finish_tcp_listener_bind(listener: TcpListener) -> io::Result<MinkTcpListener> {
    listener.set_nonblocking(true)?;
    let local_addr = listener.local_addr()?;
    let poll = netpoller::register(raw_poll_fd(&listener))?;
    Ok(MinkTcpListener {
        inner: Arc::new(TcpListenerInner {
            sock: RwLock::new(Some(listener)),
            poll,
            local_addr,
        }),
    })
}

#[inline(never)]
fn try_accept_raw(sock: &RwLock<Option<TcpListener>>) -> io::Result<(TcpStream, SocketAddr)> {
    let guard = sock.read().expect("tcp listener lock poisoned");
    let Some(listener) = guard.as_ref() else {
        return Err(closed_err());
    };
    listener.accept()
}

#[inline(never)]
fn finish_accepted_stream(
    stream: TcpStream,
    peer_addr: SocketAddr,
    fallback_local: SocketAddr,
) -> io::Result<(MinkTcpStream, SocketAddr)> {
    stream.set_nonblocking(true)?;
    let local_addr = stream.local_addr().unwrap_or(fallback_local);
    let poll = netpoller::register(raw_poll_fd(&stream))?;
    Ok((
        MinkTcpStream::from_std(stream, poll, local_addr, peer_addr),
        peer_addr,
    ))
}

#[inline(never)]
fn try_tcp_read(sock: &RwLock<Option<TcpStream>>, buf: &mut [u8]) -> io::Result<usize> {
    let guard = sock.read().expect("tcp stream lock poisoned");
    let Some(mut stream) = guard.as_ref() else {
        return Err(closed_err());
    };
    stream.read(buf)
}

#[inline(never)]
fn try_tcp_write(sock: &RwLock<Option<TcpStream>>, buf: &[u8]) -> io::Result<usize> {
    let guard = sock.read().expect("tcp stream lock poisoned");
    let Some(mut stream) = guard.as_ref() else {
        return Err(closed_err());
    };
    stream.write(buf)
}

#[inline(never)]
fn std_udp_bind(addr: &str) -> io::Result<UdpSocket> {
    UdpSocket::bind(addr)
}

#[inline(never)]
fn finish_udp_bind(sock: UdpSocket) -> io::Result<MinkUdpSocket> {
    sock.set_nonblocking(true)?;
    let local_addr = sock.local_addr()?;
    let poll = netpoller::register(raw_poll_fd(&sock))?;
    Ok(MinkUdpSocket {
        inner: Arc::new(UdpSocketInner {
            sock: RwLock::new(Some(sock)),
            poll,
            local_addr,
        }),
    })
}

#[inline(never)]
fn try_udp_recv_from(
    sock: &RwLock<Option<UdpSocket>>,
    buf: &mut [u8],
) -> io::Result<(usize, SocketAddr)> {
    let guard = sock.read().expect("udp socket lock poisoned");
    let Some(sock) = guard.as_ref() else {
        return Err(closed_err());
    };
    sock.recv_from(buf)
}

#[inline(never)]
fn try_udp_send_to(
    sock: &RwLock<Option<UdpSocket>>,
    buf: &[u8],
    target: SocketAddr,
) -> io::Result<usize> {
    let guard = sock.read().expect("udp socket lock poisoned");
    let Some(sock) = guard.as_ref() else {
        return Err(closed_err());
    };
    sock.send_to(buf, target)
}

fn poll_err_to_io(err: PollError) -> io::Error {
    match err {
        PollError::TimedOut => io::Error::new(io::ErrorKind::TimedOut, "i/o timeout"),
        PollError::Closed => io::Error::new(
            io::ErrorKind::BrokenPipe,
            "use of closed network connection",
        ),
    }
}

fn closed_err() -> io::Error {
    poll_err_to_io(PollError::Closed)
}

// ============================================================================
// `MinkTcpListener`
// ============================================================================

struct TcpListenerInner {
    sock: RwLock<Option<TcpListener>>,
    poll: Arc<PollDesc>,
    local_addr: SocketAddr,
}

impl TcpListenerInner {
    #[inline(never)]
    fn close_inner(&self) -> io::Result<()> {
        let mut guard = self.sock.write().expect("tcp listener lock poisoned");
        let Some(listener) = guard.take() else {
            return Err(closed_err());
        };
        // Deregister BEFORE dropping `listener` so the OS fd stays open during `EPOLL_CTL_DEL`.
        netpoller::deregister_and_close(&self.poll, raw_poll_fd(&listener));
        drop(listener);
        Ok(())
    }
}

impl Drop for TcpListenerInner {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

/// Non-blocking TCP listener integrated with the Mink netpoller.
#[derive(Clone)]
pub struct MinkTcpListener {
    inner: Arc<TcpListenerInner>,
}

impl MinkTcpListener {
    /// Binds a non-blocking TCP listener to `addr` and registers it with the netpoller.
    #[inline(never)]
    pub fn bind(addr: &str) -> io::Result<Self> {
        let listener = {
            let _guard = SyscallGuard::enter();
            std_tcp_listener_bind(addr)
        }?;
        finish_tcp_listener_bind(listener)
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.inner.local_addr
    }

    /// Accepts an incoming TCP connection, parking the current goroutine until ready.
    #[inline(never)]
    pub fn accept(&self) -> io::Result<(MinkTcpStream, SocketAddr)> {
        loop {
            self.inner.poll.check_err(false).map_err(poll_err_to_io)?;
            let seq = self.inner.poll.read_seq();
            match try_accept_raw(&self.inner.sock) {
                Ok((stream, peer_addr)) => {
                    return finish_accepted_stream(stream, peer_addr, self.inner.local_addr);
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    self.inner.poll.wait_read(seq).map_err(poll_err_to_io)?;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }

    pub fn set_deadline(&self, deadline: Option<Instant>) -> io::Result<()> {
        self.inner
            .poll
            .set_deadline(false, deadline)
            .map_err(poll_err_to_io)
    }

    pub fn close(&self) -> io::Result<()> {
        self.inner.close_inner()
    }
}

// ============================================================================
// `MinkTcpStream`
// ============================================================================

struct TcpStreamInner {
    sock: RwLock<Option<TcpStream>>,
    poll: Arc<PollDesc>,
    local_addr: SocketAddr,
    peer_addr: SocketAddr,
}

impl TcpStreamInner {
    #[inline(never)]
    fn close_inner(&self) -> io::Result<()> {
        let mut guard = self.sock.write().expect("tcp stream lock poisoned");
        let Some(stream) = guard.take() else {
            return Err(closed_err());
        };
        netpoller::deregister_and_close(&self.poll, raw_poll_fd(&stream));
        drop(stream);
        Ok(())
    }
}

impl Drop for TcpStreamInner {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

/// Non-blocking TCP stream integrated with the Mink netpoller.
#[derive(Clone)]
pub struct MinkTcpStream {
    inner: Arc<TcpStreamInner>,
}

impl std::fmt::Debug for MinkTcpStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MinkTcpStream")
            .field("local_addr", &self.inner.local_addr)
            .field("peer_addr", &self.inner.peer_addr)
            .finish()
    }
}

impl MinkTcpStream {
    fn from_std(
        stream: TcpStream,
        poll: Arc<PollDesc>,
        local_addr: SocketAddr,
        peer_addr: SocketAddr,
    ) -> Self {
        Self {
            inner: Arc::new(TcpStreamInner {
                sock: RwLock::new(Some(stream)),
                poll,
                local_addr,
                peer_addr,
            }),
        }
    }

    /// Connects to `addr` without blocking the executing `M` OS thread.
    #[inline(never)]
    pub fn connect(addr: &str) -> io::Result<Self> {
        Self::connect_inner(addr, None)
    }

    /// Connects to `addr` with a timeout without blocking the executing `M` OS thread.
    #[inline(never)]
    pub fn connect_timeout(addr: &str, timeout: Duration) -> io::Result<Self> {
        Self::connect_inner(addr, Some(timeout))
    }

    #[inline(never)]
    fn connect_inner(addr: &str, timeout: Option<Duration>) -> io::Result<Self> {
        let addrs: Vec<SocketAddr> = if let Ok(parsed) = addr.parse::<SocketAddr>() {
            vec![parsed]
        } else {
            let res = {
                let _guard = SyscallGuard::enter();
                resolve_socket_addrs(addr)
            };
            res?
        };
        if addrs.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "could not resolve any socket addresses",
            ));
        }

        let deadline = timeout.map(|t| monotonic_now() + t);
        let mut last_err: Option<io::Error> = None;

        for sock_addr in addrs {
            match connect_one_addr(sock_addr, deadline) {
                Ok(stream) => return Ok(stream),
                Err(err) => last_err = Some(err),
            }
        }

        Err(last_err.unwrap_or_else(|| io::Error::other("tcp connect failed")))
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.inner.local_addr
    }

    pub fn peer_addr(&self) -> SocketAddr {
        self.inner.peer_addr
    }

    #[inline(never)]
    pub fn read(&self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.poll.check_err(false).map_err(poll_err_to_io)?;
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            self.inner.poll.check_err(false).map_err(poll_err_to_io)?;
            let seq = self.inner.poll.read_seq();
            match try_tcp_read(&self.inner.sock, buf) {
                Ok(n) => return Ok(n),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    self.inner.poll.wait_read(seq).map_err(poll_err_to_io)?;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }

    #[inline(never)]
    pub fn write(&self, buf: &[u8]) -> io::Result<usize> {
        self.inner.poll.check_err(true).map_err(poll_err_to_io)?;
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            self.inner.poll.check_err(true).map_err(poll_err_to_io)?;
            let seq = self.inner.poll.write_seq();
            match try_tcp_write(&self.inner.sock, buf) {
                Ok(n) => return Ok(n),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    self.inner.poll.wait_write(seq).map_err(poll_err_to_io)?;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }

    #[inline(never)]
    pub fn write_all(&self, mut buf: &[u8]) -> io::Result<()> {
        while !buf.is_empty() {
            let n = self.write(buf)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "failed to write whole buffer",
                ));
            }
            buf = &buf[n..];
        }
        Ok(())
    }

    pub fn set_deadline(&self, deadline: Option<Instant>) -> io::Result<()> {
        self.set_read_deadline(deadline)?;
        self.set_write_deadline(deadline)
    }

    pub fn set_read_deadline(&self, deadline: Option<Instant>) -> io::Result<()> {
        self.inner
            .poll
            .set_deadline(false, deadline)
            .map_err(poll_err_to_io)
    }

    pub fn set_write_deadline(&self, deadline: Option<Instant>) -> io::Result<()> {
        self.inner
            .poll
            .set_deadline(true, deadline)
            .map_err(poll_err_to_io)
    }

    #[inline(never)]
    pub fn shutdown(&self, how: Shutdown) -> io::Result<()> {
        let guard = self.inner.sock.read().expect("tcp stream lock poisoned");
        let Some(stream) = guard.as_ref() else {
            return Err(closed_err());
        };
        stream.shutdown(how)
    }

    pub fn close(&self) -> io::Result<()> {
        self.inner.close_inner()
    }
}

#[cfg(unix)]
enum ConnectPollOutcome {
    Connected {
        local_addr: SocketAddr,
        peer_addr: SocketAddr,
    },
    Pending,
}

#[cfg(unix)]
#[inline(never)]
fn start_nonblocking_connect(sock_addr: SocketAddr) -> io::Result<(TcpStream, bool)> {
    let family = match sock_addr {
        SocketAddr::V4(_) => libc::AF_INET,
        SocketAddr::V6(_) => libc::AF_INET6,
    };

    #[cfg(any(target_os = "linux", target_os = "freebsd", target_os = "openbsd"))]
    let fd = unsafe {
        libc::socket(
            family,
            libc::SOCK_STREAM | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
            0,
        )
    };
    #[cfg(not(any(target_os = "linux", target_os = "freebsd", target_os = "openbsd")))]
    let fd = unsafe { libc::socket(family, libc::SOCK_STREAM, 0) };

    if fd < 0 {
        return Err(io::Error::last_os_error());
    }

    // Wrap immediately in `TcpStream` for RAII fd ownership on any error path.
    // SAFETY: `fd` is a freshly created owned TCP socket descriptor.
    let stream = unsafe { TcpStream::from_raw_fd(fd) };
    #[cfg(not(any(target_os = "linux", target_os = "freebsd", target_os = "openbsd")))]
    {
        unsafe {
            let _ = libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
        }
        stream.set_nonblocking(true)?;
    }

    let (storage, socklen) = socket_addr_to_storage(sock_addr);
    let rc = unsafe {
        libc::connect(
            fd,
            (&storage as *const libc::sockaddr_storage).cast::<libc::sockaddr>(),
            socklen,
        )
    };
    if rc == 0 {
        return Ok((stream, true));
    }

    let err = io::Error::last_os_error();
    let raw_err = err.raw_os_error();
    if raw_err != Some(libc::EINPROGRESS) && raw_err != Some(libc::EINTR) {
        return Err(err);
    }
    Ok((stream, false))
}

#[cfg(unix)]
#[inline(never)]
fn finish_immediate_connect(stream: TcpStream, sock_addr: SocketAddr) -> io::Result<MinkTcpStream> {
    let poll = netpoller::register(raw_poll_fd(&stream))?;
    let local_addr = stream.local_addr().unwrap_or(sock_addr);
    let peer_addr = stream.peer_addr().unwrap_or(sock_addr);
    Ok(MinkTcpStream::from_std(stream, poll, local_addr, peer_addr))
}

#[cfg(unix)]
#[inline(never)]
fn poll_connect_completion(
    stream: &TcpStream,
    sock_addr: SocketAddr,
) -> io::Result<ConnectPollOutcome> {
    let fd = stream.as_raw_fd();
    let mut so_err: libc::c_int = 0;
    let mut opt_len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    let grc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_ERROR,
            (&mut so_err as *mut libc::c_int).cast(),
            &mut opt_len,
        )
    };
    if grc != 0 {
        return Err(io::Error::last_os_error());
    }
    if so_err == 0 {
        match stream.peer_addr() {
            Ok(peer_addr) => {
                let local_addr = stream.local_addr().unwrap_or(sock_addr);
                return Ok(ConnectPollOutcome::Connected {
                    local_addr,
                    peer_addr,
                });
            }
            Err(e) if e.kind() == io::ErrorKind::NotConnected => {
                return Ok(ConnectPollOutcome::Pending);
            }
            Err(e) => return Err(e),
        }
    }
    if so_err == libc::EINPROGRESS {
        return Ok(ConnectPollOutcome::Pending);
    }
    Err(io::Error::from_raw_os_error(so_err))
}

#[cfg(unix)]
#[inline(never)]
fn connect_one_addr(sock_addr: SocketAddr, deadline: Option<Instant>) -> io::Result<MinkTcpStream> {
    if deadline.is_some_and(|d| monotonic_now() >= d) {
        return Err(poll_err_to_io(PollError::TimedOut));
    }

    let (stream, immediate) = start_nonblocking_connect(sock_addr)?;
    if immediate {
        return finish_immediate_connect(stream, sock_addr);
    }

    let fd = raw_poll_fd(&stream);
    let poll = netpoller::register(fd)?;
    if let Some(d) = deadline
        && let Err(pe) = poll.set_deadline(true, Some(d))
    {
        netpoller::deregister_and_close(&poll, fd);
        return Err(poll_err_to_io(pe));
    }

    // Start with `wseq = 0` so an immediate `EPOLLOUT`/`EVFILT_WRITE` emitted upon
    // `register(fd)` for a fast loopback handshake is never missed.
    let mut wseq = 0u64;
    loop {
        if let Err(pe) = poll.wait_write(wseq) {
            netpoller::deregister_and_close(&poll, fd);
            return Err(poll_err_to_io(pe));
        }
        // Capture `write_seq` BEFORE inspecting kernel socket state (`getsockopt` / `peer_addr`)
        // so any edge-triggered completion arriving during those syscalls advances `write_seq`
        // past `next_wseq` and cannot be lost on retry.
        let next_wseq = poll.write_seq();

        match poll_connect_completion(&stream, sock_addr) {
            Ok(ConnectPollOutcome::Connected {
                local_addr,
                peer_addr,
            }) => {
                if deadline.is_some() {
                    let _ = poll.set_deadline(true, None);
                }
                return Ok(MinkTcpStream::from_std(stream, poll, local_addr, peer_addr));
            }
            Ok(ConnectPollOutcome::Pending) => {
                wseq = next_wseq;
            }
            Err(e) => {
                netpoller::deregister_and_close(&poll, fd);
                return Err(e);
            }
        }
    }
}

#[cfg(unix)]
fn socket_addr_to_storage(addr: SocketAddr) -> (libc::sockaddr_storage, libc::socklen_t) {
    let mut storage: libc::sockaddr_storage = unsafe { std::mem::zeroed() };
    match addr {
        SocketAddr::V4(v4) => {
            let sa = unsafe { &mut *(&mut storage as *mut _ as *mut libc::sockaddr_in) };
            #[cfg(any(
                target_os = "macos",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "dragonfly"
            ))]
            {
                sa.sin_len = std::mem::size_of::<libc::sockaddr_in>() as u8;
            }
            sa.sin_family = libc::AF_INET as libc::sa_family_t;
            sa.sin_port = v4.port().to_be();
            sa.sin_addr = libc::in_addr {
                s_addr: u32::from_ne_bytes(v4.ip().octets()),
            };
            (
                storage,
                std::mem::size_of::<libc::sockaddr_in>() as libc::socklen_t,
            )
        }
        SocketAddr::V6(v6) => {
            let sa = unsafe { &mut *(&mut storage as *mut _ as *mut libc::sockaddr_in6) };
            #[cfg(any(
                target_os = "macos",
                target_os = "freebsd",
                target_os = "openbsd",
                target_os = "dragonfly"
            ))]
            {
                sa.sin6_len = std::mem::size_of::<libc::sockaddr_in6>() as u8;
            }
            sa.sin6_family = libc::AF_INET6 as libc::sa_family_t;
            sa.sin6_port = v6.port().to_be();
            sa.sin6_flowinfo = v6.flowinfo().to_be();
            sa.sin6_addr = libc::in6_addr {
                s6_addr: v6.ip().octets(),
            };
            sa.sin6_scope_id = v6.scope_id();
            (
                storage,
                std::mem::size_of::<libc::sockaddr_in6>() as libc::socklen_t,
            )
        }
    }
}

#[cfg(not(unix))]
#[inline(never)]
fn std_tcp_connect_blocking(
    sock_addr: SocketAddr,
    deadline: Option<Instant>,
) -> io::Result<TcpStream> {
    match deadline {
        Some(d) => {
            let rem = d.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Err(poll_err_to_io(PollError::TimedOut));
            }
            TcpStream::connect_timeout(&sock_addr, rem)
        }
        None => TcpStream::connect(sock_addr),
    }
}

#[cfg(not(unix))]
#[inline(never)]
fn finish_tcp_connect_non_unix(
    stream: TcpStream,
    sock_addr: SocketAddr,
) -> io::Result<MinkTcpStream> {
    stream.set_nonblocking(true)?;
    let local_addr = stream.local_addr().unwrap_or(sock_addr);
    let peer_addr = stream.peer_addr().unwrap_or(sock_addr);
    let poll = netpoller::register(raw_poll_fd(&stream))?;
    Ok(MinkTcpStream::from_std(stream, poll, local_addr, peer_addr))
}

#[cfg(not(unix))]
#[inline(never)]
fn connect_one_addr(sock_addr: SocketAddr, deadline: Option<Instant>) -> io::Result<MinkTcpStream> {
    let stream = {
        let _guard = SyscallGuard::enter();
        std_tcp_connect_blocking(sock_addr, deadline)
    }?;
    finish_tcp_connect_non_unix(stream, sock_addr)
}

// ============================================================================
// `MinkUdpSocket`
// ============================================================================

struct UdpSocketInner {
    sock: RwLock<Option<UdpSocket>>,
    poll: Arc<PollDesc>,
    local_addr: SocketAddr,
}

impl UdpSocketInner {
    #[inline(never)]
    fn close_inner(&self) -> io::Result<()> {
        let mut guard = self.sock.write().expect("udp socket lock poisoned");
        let Some(sock) = guard.take() else {
            return Err(closed_err());
        };
        netpoller::deregister_and_close(&self.poll, raw_poll_fd(&sock));
        drop(sock);
        Ok(())
    }
}

impl Drop for UdpSocketInner {
    fn drop(&mut self) {
        let _ = self.close_inner();
    }
}

/// Non-blocking UDP socket integrated with the Mink netpoller.
#[derive(Clone)]
pub struct MinkUdpSocket {
    inner: Arc<UdpSocketInner>,
}

impl MinkUdpSocket {
    /// Binds a non-blocking UDP socket to `addr` and registers it with the netpoller.
    #[inline(never)]
    pub fn bind(addr: &str) -> io::Result<Self> {
        let sock = {
            let _guard = SyscallGuard::enter();
            std_udp_bind(addr)
        }?;
        finish_udp_bind(sock)
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.inner.local_addr
    }

    #[inline(never)]
    pub fn recv_from(&self, buf: &mut [u8]) -> io::Result<(usize, SocketAddr)> {
        loop {
            self.inner.poll.check_err(false).map_err(poll_err_to_io)?;
            let seq = self.inner.poll.read_seq();
            match try_udp_recv_from(&self.inner.sock, buf) {
                Ok(pair) => return Ok(pair),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    self.inner.poll.wait_read(seq).map_err(poll_err_to_io)?;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }

    #[inline(never)]
    pub fn send_to(&self, buf: &[u8], addr: &str) -> io::Result<usize> {
        let target: SocketAddr = if let Ok(parsed) = addr.parse::<SocketAddr>() {
            parsed
        } else {
            let res = {
                let _guard = SyscallGuard::enter();
                resolve_first_socket_addr(addr)
            };
            res?
        };
        loop {
            self.inner.poll.check_err(true).map_err(poll_err_to_io)?;
            let seq = self.inner.poll.write_seq();
            match try_udp_send_to(&self.inner.sock, buf, target) {
                Ok(n) => return Ok(n),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    self.inner.poll.wait_write(seq).map_err(poll_err_to_io)?;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }

    pub fn set_deadline(&self, deadline: Option<Instant>) -> io::Result<()> {
        self.set_read_deadline(deadline)?;
        self.set_write_deadline(deadline)
    }

    pub fn set_read_deadline(&self, deadline: Option<Instant>) -> io::Result<()> {
        self.inner
            .poll
            .set_deadline(false, deadline)
            .map_err(poll_err_to_io)
    }

    pub fn set_write_deadline(&self, deadline: Option<Instant>) -> io::Result<()> {
        self.inner
            .poll
            .set_deadline(true, deadline)
            .map_err(poll_err_to_io)
    }

    pub fn close(&self) -> io::Result<()> {
        self.inner.close_inner()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::thread;

    use super::*;
    use crate::gc;
    use crate::netpoller::netpoll_stats;
    use crate::sched::{mink_rt_go_spawn, sched_stats};
    use crate::timer::timer_stats;

    fn spawn_closure<F>(f: F)
    where
        F: FnOnce() + Send + 'static,
    {
        extern "C" fn closure_thunk(raw: *mut u8) {
            let boxed: Box<Box<dyn FnOnce() + Send>> =
                unsafe { Box::from_raw(raw as *mut Box<dyn FnOnce() + Send>) };
            boxed();
        }
        let outer: Box<Box<dyn FnOnce() + Send>> = Box::new(Box::new(f));
        mink_rt_go_spawn(closure_thunk, Box::into_raw(outer) as *mut u8);
    }

    #[test]
    fn tcp_loopback_concurrent_goroutines_accept_dial_echo() {
        let before = netpoll_stats();
        let listener = MinkTcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().to_string();
        let num_clients = 16usize;

        let accepted = Arc::new(AtomicUsize::new(0));
        let accepted_srv = Arc::clone(&accepted);
        let listener_srv = listener.clone();

        // Server accept loop goroutine (blocks parked in `accept()` before any client dials).
        spawn_closure(move || {
            while let Ok((stream, _peer)) = listener_srv.accept() {
                accepted_srv.fetch_add(1, Ordering::AcqRel);
                spawn_closure(move || {
                    let mut buf = [0u8; 64];
                    if let Ok(n) = stream.read(&mut buf) {
                        let _ = stream.write_all(&buf[..n]);
                    }
                    let _ = stream.close();
                });
            }
        });

        // Give server goroutine a brief moment to park in `accept()`.
        thread::sleep(Duration::from_millis(10));

        let clients_done = Arc::new(AtomicUsize::new(0));
        for i in 0..num_clients {
            let addr_c = addr.clone();
            let done_c = Arc::clone(&clients_done);
            spawn_closure(move || {
                let stream = MinkTcpStream::connect(&addr_c).expect("client connect");
                let msg = format!("hello-mink-{i}");
                stream.write_all(msg.as_bytes()).expect("client write");
                let mut reply = vec![0u8; msg.len()];
                let mut got = 0usize;
                while got < reply.len() {
                    let n = stream.read(&mut reply[got..]).expect("client read");
                    assert!(n > 0, "unexpected EOF on echo stream");
                    got += n;
                }
                assert_eq!(reply, msg.as_bytes());
                let _ = stream.close();
                done_c.fetch_add(1, Ordering::Release);
            });
        }

        let deadline = Instant::now() + Duration::from_secs(10);
        while clients_done.load(Ordering::Acquire) < num_clients {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for TCP echo clients ({}/{})",
                clients_done.load(Ordering::Acquire),
                num_clients
            );
            thread::sleep(Duration::from_millis(2));
        }
        listener.close().expect("close listener");
        // Allow server echo goroutines to finish closing their streams.
        thread::sleep(Duration::from_millis(20));

        let after = netpoll_stats();
        assert_eq!(after.poller_threads, 1);
        assert!(
            after.total_registrations >= before.total_registrations + 1 + (2 * num_clients as u64)
        );
        assert!(after.total_polls > before.total_polls);
        assert!(after.parked_reads > before.parked_reads);
        assert!(after.total_wakeups > before.total_wakeups);
    }

    #[test]
    fn tcp_many_parked_readers_do_not_starve_m_or_stall_gc() {
        let listener = MinkTcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().to_string();
        let max_w = sched_stats().max_workers.max(4);
        let pairs = max_w * 3;

        let mut clients = Vec::with_capacity(pairs);
        let readers_started = Arc::new(AtomicUsize::new(0));
        let readers_done = Arc::new(AtomicUsize::new(0));

        for _ in 0..pairs {
            let client = MinkTcpStream::connect(&addr).expect("connect pair");
            let (server, _) = listener.accept().expect("accept pair");
            clients.push(client);

            let started = Arc::clone(&readers_started);
            let done = Arc::clone(&readers_done);
            spawn_closure(move || {
                let mut b = [0u8; 1];
                started.fetch_add(1, Ordering::Release);
                let n = server.read(&mut b).expect("server read 1 byte");
                assert_eq!(n, 1);
                assert_eq!(b[0], 0x42);
                let _ = server.close();
                done.fetch_add(1, Ordering::Release);
            });
        }

        let start_deadline = Instant::now() + Duration::from_secs(5);
        while readers_started.load(Ordering::Acquire) < pairs {
            assert!(Instant::now() < start_deadline, "readers failed to start");
            thread::sleep(Duration::from_millis(2));
        }
        thread::sleep(Duration::from_millis(15));

        // While all `pairs` (`3 * max_workers`) goroutines are parked in `read()`:
        // 1. Additional goroutines must run and complete promptly.
        let compute_done = Arc::new(AtomicBool::new(false));
        let compute_cb = Arc::clone(&compute_done);
        spawn_closure(move || {
            compute_cb.store(true, Ordering::Release);
        });
        let comp_deadline = Instant::now() + Duration::from_secs(5);
        while !compute_done.load(Ordering::Acquire) {
            assert!(
                Instant::now() < comp_deadline,
                "compute goroutine starved while readers parked"
            );
            thread::sleep(Duration::from_millis(2));
        }

        // 2. STW GC must complete promptly without stalling.
        gc::mink_rt_gc_collect();

        // Unblock all parked readers by writing 1 byte to each peer.
        for client in &clients {
            client.write_all(&[0x42]).expect("write wake byte");
        }
        let finish_deadline = Instant::now() + Duration::from_secs(5);
        while readers_done.load(Ordering::Acquire) < pairs {
            assert!(
                Instant::now() < finish_deadline,
                "parked readers failed to wake ({}/{})",
                readers_done.load(Ordering::Acquire),
                pairs
            );
            thread::sleep(Duration::from_millis(2));
        }
        for client in clients {
            let _ = client.close();
        }
        let _ = listener.close();
    }

    #[test]
    fn udp_loopback_goroutine_recv_send() {
        let before = netpoll_stats();
        let sock_a = MinkUdpSocket::bind("127.0.0.1:0").expect("bind udp A");
        let sock_b = MinkUdpSocket::bind("127.0.0.1:0").expect("bind udp B");
        let addr_a = sock_a.local_addr().to_string();

        let done = Arc::new(AtomicBool::new(false));
        let done_a = Arc::clone(&done);
        let a_clone = sock_a.clone();
        spawn_closure(move || {
            let mut buf = [0u8; 64];
            let (n, peer) = a_clone.recv_from(&mut buf).expect("udp recv_from");
            assert_eq!(&buf[..n], b"ping-udp");
            a_clone
                .send_to(b"pong-udp", &peer.to_string())
                .expect("udp echo send_to");
            done_a.store(true, Ordering::Release);
        });

        thread::sleep(Duration::from_millis(10));
        sock_b
            .send_to(b"ping-udp", &addr_a)
            .expect("udp client send_to");
        let mut reply = [0u8; 64];
        let (n, from) = sock_b.recv_from(&mut reply).expect("udp client recv_from");
        assert_eq!(&reply[..n], b"pong-udp");
        assert_eq!(from, sock_a.local_addr());

        let deadline = Instant::now() + Duration::from_secs(5);
        while !done.load(Ordering::Acquire) {
            assert!(
                Instant::now() < deadline,
                "udp echo goroutine did not finish"
            );
            thread::sleep(Duration::from_millis(2));
        }

        let _ = sock_a.close();
        let _ = sock_b.close();
        let after = netpoll_stats();
        assert!(after.total_registrations >= before.total_registrations + 2);
        assert!(after.total_wakeups > before.total_wakeups);
    }

    #[test]
    fn tcp_read_and_write_deadline_timeout_recovery_and_cancel() {
        let listener = MinkTcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().to_string();
        let client = MinkTcpStream::connect(&addr).expect("connect");
        let (server, _) = listener.accept().expect("accept");

        // 1. Read deadline (30ms) on idle peer inside a goroutine -> TimedOut.
        let goroutine_timed_out = Arc::new(AtomicBool::new(false));
        let g_flag = Arc::clone(&goroutine_timed_out);
        let srv_g = server.clone();
        spawn_closure(move || {
            srv_g
                .set_read_deadline(Some(Instant::now() + Duration::from_millis(30)))
                .expect("set read deadline");
            let mut buf = [0u8; 16];
            let err = srv_g.read(&mut buf).expect_err("expected read timeout");
            assert_eq!(err.kind(), io::ErrorKind::TimedOut);
            g_flag.store(true, Ordering::Release);
        });
        let d = Instant::now() + Duration::from_secs(5);
        while !goroutine_timed_out.load(Ordering::Acquire) {
            assert!(Instant::now() < d, "goroutine read deadline did not fire");
            thread::sleep(Duration::from_millis(2));
        }

        // 2. Read deadline on external OS thread -> TimedOut.
        server
            .set_read_deadline(Some(Instant::now() + Duration::from_millis(25)))
            .expect("set os-thread read deadline");
        let mut buf = [0u8; 16];
        let err = server
            .read(&mut buf)
            .expect_err("expected os-thread timeout");
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);

        // 3. Clear deadline -> socket stays alive and reads subsequent peer data cleanly!
        server.set_read_deadline(None).expect("clear read deadline");
        client.write_all(b"alive").expect("write after timeout");
        let n = server.read(&mut buf).expect("read after clearing deadline");
        assert_eq!(&buf[..n], b"alive");

        // 4. Already-past deadline -> returns TimedOut immediately even when data is buffered.
        client.write_all(b"buffered").expect("write buffered bytes");
        thread::sleep(Duration::from_millis(5));
        server
            .set_read_deadline(Some(Instant::now() - Duration::from_millis(10)))
            .expect("set past deadline");
        let err = server
            .read(&mut buf)
            .expect_err("expected immediate timeout");
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);

        // 5. Long (60s) deadline is scheduled on the wheel and cancelled immediately when cleared.
        let before_sched = timer_stats().total_scheduled;
        server
            .set_read_deadline(Some(Instant::now() + Duration::from_secs(60)))
            .expect("set long deadline");
        let handle = server
            .inner
            .poll
            .timer_handle(false)
            .expect("long read deadline must attach a TimerHandle");
        assert!(
            crate::timer::is_timer_pending(handle),
            "scheduled socket deadline must be present in the timer wheel"
        );
        assert!(timer_stats().total_scheduled > before_sched);
        assert!(timer_stats().pending >= 1);

        server
            .set_read_deadline(None)
            .expect("cancel long deadline");
        assert!(
            server.inner.poll.timer_handle(false).is_none(),
            "clearing read deadline must detach its TimerHandle"
        );
        assert!(
            !crate::timer::is_timer_pending(handle),
            "clearing a socket deadline must cancel its wheel timer immediately"
        );
        // Drain the previously sent buffered bytes.
        let n = server.read(&mut buf).expect("read buffered bytes");
        assert_eq!(&buf[..n], b"buffered");

        // 6. Write deadline against non-reading peer filling kernel send buffer -> TimedOut + parked_writes.
        let before_w = netpoll_stats();
        client
            .set_write_deadline(Some(Instant::now() + Duration::from_millis(40)))
            .expect("set write deadline");
        let chunk = vec![0xABu8; 64 * 1024];
        let mut hit_write_timeout = false;
        for _ in 0..512 {
            match client.write(&chunk) {
                Ok(_) => continue,
                Err(e) if e.kind() == io::ErrorKind::TimedOut => {
                    hit_write_timeout = true;
                    break;
                }
                Err(e) => panic!("unexpected write error while filling send buffer: {e}"),
            }
        }
        assert!(
            hit_write_timeout,
            "expected write deadline timeout when peer stops reading"
        );
        let after_w = netpoll_stats();
        assert!(after_w.parked_writes > before_w.parked_writes);

        let _ = client.close();
        let _ = server.close();
        let _ = listener.close();
    }

    #[test]
    fn close_unblocks_parked_accept_and_read_and_fd_reuse_safety() {
        // 1. Closing listener unblocks parked `accept()` goroutine promptly.
        let listener = MinkTcpListener::bind("127.0.0.1:0").expect("bind");
        let accept_unblocked = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&accept_unblocked);
        let l_clone = listener.clone();
        spawn_closure(move || {
            let err = l_clone.accept().expect_err("accept should fail on close");
            assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
            flag.store(true, Ordering::Release);
        });
        thread::sleep(Duration::from_millis(15));
        listener.close().expect("close listener");
        let d = Instant::now() + Duration::from_secs(5);
        while !accept_unblocked.load(Ordering::Acquire) {
            assert!(Instant::now() < d, "parked accept did not unblock on close");
            thread::sleep(Duration::from_millis(2));
        }

        // 2. Closing stream unblocks parked `read()` goroutine promptly.
        let listener2 = MinkTcpListener::bind("127.0.0.1:0").expect("bind 2");
        let addr2 = listener2.local_addr().to_string();
        let client = MinkTcpStream::connect(&addr2).expect("connect 2");
        let (server, _) = listener2.accept().expect("accept 2");
        let read_unblocked = Arc::new(AtomicBool::new(false));
        let rflag = Arc::clone(&read_unblocked);
        let s_clone = server.clone();
        spawn_closure(move || {
            let mut buf = [0u8; 8];
            let err = s_clone
                .read(&mut buf)
                .expect_err("read should fail on close");
            assert_eq!(err.kind(), io::ErrorKind::BrokenPipe);
            rflag.store(true, Ordering::Release);
        });
        thread::sleep(Duration::from_millis(15));
        server.close().expect("close server stream");
        let d2 = Instant::now() + Duration::from_secs(5);
        while !read_unblocked.load(Ordering::Acquire) {
            assert!(Instant::now() < d2, "parked read did not unblock on close");
            thread::sleep(Duration::from_millis(2));
        }
        let _ = client.close();

        // 3. Tight open/read/write/close loop reusing OS fd numbers across 50 connections.
        for i in 0..50u8 {
            let c = MinkTcpStream::connect(&addr2).expect("loop connect");
            let (s, _) = listener2.accept().expect("loop accept");
            c.write_all(&[i]).expect("loop write");
            let mut b = [0u8; 1];
            let n = s.read(&mut b).expect("loop read");
            assert_eq!(n, 1);
            assert_eq!(b[0], i);
            c.close().expect("loop close c");
            s.close().expect("loop close s");
        }
        let _ = listener2.close();
    }

    #[cfg(unix)]
    #[test]
    fn socket_addr_to_storage_encodes_v4_and_v6_network_byte_order() {
        use std::net::{Ipv4Addr, Ipv6Addr, SocketAddrV4, SocketAddrV6};

        let v4 = SocketAddr::V4(SocketAddrV4::new(Ipv4Addr::new(127, 0, 0, 1), 8080));
        let (st4, len4) = socket_addr_to_storage(v4);
        assert_eq!(
            len4 as usize,
            std::mem::size_of::<libc::sockaddr_in>(),
            "sockaddr_in length mismatch"
        );
        let sa4 = unsafe { &*(&st4 as *const _ as *const libc::sockaddr_in) };
        assert_eq!(sa4.sin_family as libc::c_int, libc::AF_INET);
        assert_eq!(sa4.sin_port, 8080u16.to_be());
        assert_eq!(sa4.sin_addr.s_addr, u32::from_ne_bytes([127, 0, 0, 1]));

        let flow: u32 = 0x0001_2345;
        let scope: u32 = 7;
        let v6 = SocketAddr::V6(SocketAddrV6::new(Ipv6Addr::LOCALHOST, 8080, flow, scope));
        let (st6, len6) = socket_addr_to_storage(v6);
        assert_eq!(
            len6 as usize,
            std::mem::size_of::<libc::sockaddr_in6>(),
            "sockaddr_in6 length mismatch"
        );
        let sa6 = unsafe { &*(&st6 as *const _ as *const libc::sockaddr_in6) };
        assert_eq!(sa6.sin6_family as libc::c_int, libc::AF_INET6);
        assert_eq!(sa6.sin6_port, 8080u16.to_be());
        assert_eq!(
            sa6.sin6_flowinfo,
            flow.to_be(),
            "sin6_flowinfo must be encoded in network byte order"
        );
        assert_eq!(sa6.sin6_addr.s6_addr, Ipv6Addr::LOCALHOST.octets());
        assert_eq!(
            sa6.sin6_scope_id, scope,
            "sin6_scope_id must remain in host byte order"
        );
    }

    #[test]
    fn tcp_connect_timeout_zero_deadline_and_clears_deadline_on_success() {
        let listener = MinkTcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().to_string();

        // Zero timeout must fail deterministically with TimedOut even on loopback.
        let err = MinkTcpStream::connect_timeout(&addr, Duration::ZERO)
            .expect_err("zero connect timeout must fail with TimedOut");
        assert_eq!(err.kind(), io::ErrorKind::TimedOut);

        // Generous timeout from OS thread succeeds and leaves no pending write deadline timer.
        let os_stream =
            MinkTcpStream::connect_timeout(&addr, Duration::from_secs(30)).expect("os connect");
        let (srv1, _) = listener.accept().expect("accept os stream");
        assert!(
            os_stream.inner.poll.timer_handle(true).is_none(),
            "connect_timeout must clear write deadline timer upon completion"
        );
        os_stream.write_all(b"ok-os").expect("os write");
        let mut buf = [0u8; 8];
        let n = srv1.read(&mut buf).expect("srv1 read");
        assert_eq!(&buf[..n], b"ok-os");
        let _ = os_stream.close();
        let _ = srv1.close();

        // Generous timeout from a goroutine also succeeds and leaves no pending write timer.
        let g_done = Arc::new(AtomicBool::new(false));
        let g_done_cb = Arc::clone(&g_done);
        let addr_g = addr.clone();
        spawn_closure(move || {
            let g_stream = MinkTcpStream::connect_timeout(&addr_g, Duration::from_secs(30))
                .expect("goroutine connect");
            assert!(
                g_stream.inner.poll.timer_handle(true).is_none(),
                "goroutine connect_timeout must clear write deadline timer upon completion"
            );
            g_stream.write_all(b"ok-g").expect("g write");
            let _ = g_stream.close();
            g_done_cb.store(true, Ordering::Release);
        });
        let (srv2, _) = listener.accept().expect("accept goroutine stream");
        let n2 = srv2.read(&mut buf).expect("srv2 read");
        assert_eq!(&buf[..n2], b"ok-g");
        let d = Instant::now() + Duration::from_secs(5);
        while !g_done.load(Ordering::Acquire) {
            assert!(
                Instant::now() < d,
                "goroutine connect_timeout did not finish"
            );
            thread::sleep(Duration::from_millis(2));
        }
        let _ = srv2.close();
        let _ = listener.close();
    }

    #[test]
    fn migrated_goroutines_net_and_fs_preserve_thread_errno_under_lto() {
        use std::path::{Path, PathBuf};
        use std::ptr;
        use std::sync::Mutex;

        use crate::gc::{MinkGcFrame, MinkGcRootSlot};
        use crate::string::MinkString;

        struct TempFileGuard(PathBuf);
        impl Drop for TempFileGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        #[repr(C)]
        struct TwoRootFrame {
            header: MinkGcFrame,
            slots: [MinkGcRootSlot; 2],
        }

        #[repr(C)]
        struct OneRootFrame {
            header: MinkGcFrame,
            slots: [MinkGcRootSlot; 1],
        }

        /// Intentionally `#[inline(always)]` so each migrating goroutine caller holds a
        /// dominating `call @__errno_location()` (`errno = ENOENT`) before invoking `mink-rt`
        /// socket/fs methods — directly guarding against Fat-LTO cross-migration CSE.
        #[inline(always)]
        fn poison_thread_errno_enoent(missing: &Path) {
            let _ = std::hint::black_box(std::fs::File::open(missing));
            let _ = std::hint::black_box(io::Error::last_os_error().raw_os_error());
        }

        fn record_io_err(
            label: &str,
            err: &io::Error,
            not_found_hits: &AtomicUsize,
            other_errs: &Mutex<Vec<String>>,
        ) {
            if err.kind() == io::ErrorKind::NotFound {
                not_found_hits.fetch_add(1, Ordering::Relaxed);
            }
            other_errs
                .lock()
                .expect("err log lock poisoned")
                .push(format!("{label}: {err:?}"));
        }

        static TEST_SEQ: AtomicUsize = AtomicUsize::new(1);
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let existing_path =
            std::env::temp_dir().join(format!("mink_rt_net_lto_ok_{pid}_{seq}.txt"));
        let scratch_path =
            std::env::temp_dir().join(format!("mink_rt_net_lto_scratch_{pid}_{seq}.txt"));
        let missing_path =
            std::env::temp_dir().join(format!("mink_rt_net_lto_missing_{pid}_{seq}.txt"));
        let _ = std::fs::remove_file(&missing_path);
        let _ = std::fs::remove_file(&scratch_path);
        std::fs::write(&existing_path, "mink-lto-errno-ok").expect("write temp file");
        let _existing_guard = TempFileGuard(existing_path.clone());
        let _scratch_guard = TempFileGuard(scratch_path.clone());

        let before = netpoll_stats();
        let not_found_errors = Arc::new(AtomicUsize::new(0));
        let other_errors: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let migrations = Arc::new(AtomicUsize::new(0));

        // Background component: 16 migrating goroutines continuously poisoning worker `errno`
        // with `ENOENT` while running `mink_rt_os_read_file` + `<-time.After(1)`.
        let stop_poisoners = Arc::new(AtomicBool::new(false));
        let poisoners_done = Arc::new(AtomicUsize::new(0));
        let num_poisoners = 16usize;
        let existing_str = existing_path.to_string_lossy().into_owned();
        let missing_str = missing_path.to_string_lossy().into_owned();
        for _ in 0..num_poisoners {
            let stop = Arc::clone(&stop_poisoners);
            let done = Arc::clone(&poisoners_done);
            let oe = Arc::clone(&other_errors);
            let mig = Arc::clone(&migrations);
            let miss_p = missing_path.clone();
            let ok_s = existing_str.clone();
            let miss_s = missing_str.clone();
            spawn_closure(move || {
                let mut out_str = MinkString {
                    ptr: ptr::null(),
                    len: 0,
                };
                let mut timer_ch: *mut u8 = ptr::null_mut();
                let mut frame = TwoRootFrame {
                    header: MinkGcFrame {
                        prev: ptr::null_mut(),
                        count: 2,
                    },
                    slots: [
                        MinkGcRootSlot {
                            addr: &mut out_str as *mut MinkString as *mut u8,
                            desc: &crate::heap::SCALAR_PTR_DESC,
                        },
                        MinkGcRootSlot {
                            addr: &mut timer_ch as *mut *mut u8 as *mut u8,
                            desc: &crate::heap::SCALAR_PTR_DESC,
                        },
                    ],
                };
                unsafe {
                    gc::mink_rt_gc_push_frame(&mut frame.header as *mut MinkGcFrame);
                }

                let ok_ms = MinkString {
                    ptr: ok_s.as_ptr(),
                    len: ok_s.len() as i64,
                };
                let miss_ms = MinkString {
                    ptr: miss_s.as_ptr(),
                    len: miss_s.len() as i64,
                };
                let t0 = thread::current().id();
                for _ in 0..64 {
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    let _ = std::hint::black_box(std::fs::File::open(&miss_p));
                    crate::sched::mink_rt_gosched();
                    let rc_ok =
                        unsafe { crate::std_rt::mink_rt_os_read_file(&ok_ms, &mut out_str) };
                    if rc_ok != 1 {
                        oe.lock()
                            .expect("err log poisoned")
                            .push(format!("os_read_file ok expected rc=1, got {rc_ok}"));
                    } else if unsafe { out_str.as_bytes() } != b"mink-lto-errno-ok" {
                        oe.lock()
                            .expect("err log poisoned")
                            .push("os_read_file content mismatch".to_owned());
                    }
                    let rc_miss =
                        unsafe { crate::std_rt::mink_rt_os_read_file(&miss_ms, &mut out_str) };
                    if rc_miss != 0 {
                        oe.lock()
                            .expect("err log poisoned")
                            .push(format!("os_read_file missing expected rc=0, got {rc_miss}"));
                    }
                    timer_ch = crate::std_rt::mink_rt_time_after(1);
                    let mut ts: i64 = 0;
                    let ok = unsafe {
                        crate::chan::mink_rt_chan_recv(timer_ch, &mut ts as *mut i64 as *mut u8)
                    };
                    if ok != 1 {
                        oe.lock()
                            .expect("err log poisoned")
                            .push(format!("time.After recv expected ok=1, got {ok}"));
                    }
                }
                if thread::current().id() != t0 {
                    mig.fetch_add(1, Ordering::Relaxed);
                }

                gc::mink_rt_gc_pop_frame();
                done.fetch_add(1, Ordering::Release);
            });
        }

        // Exercise `mink_rt_os_write_file`, `mink_rt_os_remove`, `MinkTcpListener::bind`, and
        // `MinkUdpSocket::bind` from migrating goroutines with poisoned `errno = ENOENT`.
        let fs_bind_done = Arc::new(AtomicBool::new(false));
        {
            let done = Arc::clone(&fs_bind_done);
            let nf = Arc::clone(&not_found_errors);
            let oe = Arc::clone(&other_errors);
            let miss_p = missing_path.clone();
            let scratch_s = scratch_path.to_string_lossy().into_owned();
            spawn_closure(move || {
                let mut err_out = MinkString {
                    ptr: ptr::null(),
                    len: 0,
                };
                let mut timer_ch: *mut u8 = ptr::null_mut();
                let mut frame = TwoRootFrame {
                    header: MinkGcFrame {
                        prev: ptr::null_mut(),
                        count: 2,
                    },
                    slots: [
                        MinkGcRootSlot {
                            addr: &mut err_out as *mut MinkString as *mut u8,
                            desc: &crate::heap::SCALAR_PTR_DESC,
                        },
                        MinkGcRootSlot {
                            addr: &mut timer_ch as *mut *mut u8 as *mut u8,
                            desc: &crate::heap::SCALAR_PTR_DESC,
                        },
                    ],
                };
                unsafe {
                    gc::mink_rt_gc_push_frame(&mut frame.header as *mut MinkGcFrame);
                }

                poison_thread_errno_enoent(&miss_p);
                timer_ch = crate::std_rt::mink_rt_time_after(1);
                let mut ts: i64 = 0;
                let _ = unsafe {
                    crate::chan::mink_rt_chan_recv(timer_ch, &mut ts as *mut i64 as *mut u8)
                };

                let scratch_ms = MinkString {
                    ptr: scratch_s.as_ptr(),
                    len: scratch_s.len() as i64,
                };
                let body = b"mink-lto-scratch-body";
                let body_ms = MinkString {
                    ptr: body.as_ptr(),
                    len: body.len() as i64,
                };
                let written = unsafe {
                    crate::std_rt::mink_rt_os_write_file(&scratch_ms, &body_ms, &mut err_out)
                };
                if written != body.len() as i64 {
                    oe.lock().expect("err log poisoned").push(format!(
                        "os_write_file expected {}, got {written}",
                        body.len()
                    ));
                }
                let removed =
                    unsafe { crate::std_rt::mink_rt_os_remove(&scratch_ms, &mut err_out) };
                if removed != 1 {
                    oe.lock()
                        .expect("err log poisoned")
                        .push(format!("os_remove expected 1, got {removed}"));
                }

                match MinkTcpListener::bind("127.0.0.1:0") {
                    Ok(l) => {
                        let _ = l.close();
                    }
                    Err(e) => record_io_err("tcp_listener_bind", &e, &nf, &oe),
                }
                match MinkUdpSocket::bind("127.0.0.1:0") {
                    Ok(u) => {
                        let _ = u.close();
                    }
                    Err(e) => record_io_err("udp_socket_bind", &e, &nf, &oe),
                }

                gc::mink_rt_gc_pop_frame();
                done.store(true, Ordering::Release);
            });
        }

        // Sub-scenario 1: `MinkTcpStream::read` (16 shared-socket reader pairs = 32 goroutines).
        {
            let listener = MinkTcpListener::bind("127.0.0.1:0").expect("bind read listener");
            let addr = listener.local_addr().to_string();
            let mut clients = Vec::with_capacity(16);
            let mut servers = Vec::with_capacity(16);
            let read_started = Arc::new(AtomicUsize::new(0));
            let read_done = Arc::new(AtomicUsize::new(0));

            for _ in 0..16 {
                let client = MinkTcpStream::connect(&addr).expect("connect read pair");
                let (server, _) = listener.accept().expect("accept read pair");
                for _ in 0..2 {
                    let srv = server.clone();
                    let miss_p = missing_path.clone();
                    let started = Arc::clone(&read_started);
                    let done = Arc::clone(&read_done);
                    let nf = Arc::clone(&not_found_errors);
                    let oe = Arc::clone(&other_errors);
                    let mig = Arc::clone(&migrations);
                    spawn_closure(move || {
                        poison_thread_errno_enoent(&miss_p);
                        let t0 = thread::current().id();
                        started.fetch_add(1, Ordering::Release);
                        let mut b = [0u8; 1];
                        match srv.read(&mut b) {
                            Ok(1) if b[0] == 0x5A => {}
                            Ok(n) => {
                                oe.lock()
                                    .expect("err log poisoned")
                                    .push(format!("tcp_read unexpected n={n}, byte={:#x}", b[0]));
                            }
                            Err(e) => record_io_err("tcp_read", &e, &nf, &oe),
                        }
                        if thread::current().id() != t0 {
                            mig.fetch_add(1, Ordering::Relaxed);
                        }
                        done.fetch_add(1, Ordering::Release);
                    });
                }
                clients.push(client);
                servers.push(server);
            }

            let d = Instant::now() + Duration::from_secs(10);
            while read_started.load(Ordering::Acquire) < 32 {
                assert!(Instant::now() < d, "tcp_read goroutines failed to start");
                thread::sleep(Duration::from_millis(1));
            }
            thread::sleep(Duration::from_millis(10));

            // 1st byte wakes BOTH parked readers per socket -> losing reader migrates and retries on EAGAIN.
            for c in &clients {
                c.write_all(&[0x5A]).expect("write 1st byte");
            }
            thread::sleep(Duration::from_millis(3));
            // 2nd byte completes the remaining 16 readers.
            for c in &clients {
                c.write_all(&[0x5A]).expect("write 2nd byte");
            }

            let d = Instant::now() + Duration::from_secs(10);
            while read_done.load(Ordering::Acquire) < 32 {
                assert!(
                    Instant::now() < d,
                    "tcp_read goroutines did not finish ({}/32)",
                    read_done.load(Ordering::Acquire)
                );
                thread::sleep(Duration::from_millis(1));
            }
            for c in clients {
                let _ = c.close();
            }
            for s in servers {
                let _ = s.close();
            }
            let _ = listener.close();
        }

        // Sub-scenario 2: `MinkTcpListener::accept` + `MinkTcpStream::connect` / `connect_timeout`
        // (including `localhost` resolution + `ECONNREFUSED`).
        {
            let acc_listener = MinkTcpListener::bind("127.0.0.1:0").expect("bind accept listener");
            let acc_port = acc_listener.local_addr().port();
            let acc_addr = acc_listener.local_addr().to_string();
            let localhost_has_v4 = ("localhost", acc_port)
                .to_socket_addrs()
                .ok()
                .is_some_and(|mut it| it.any(|a| a.is_ipv4()));
            let acc_started = Arc::new(AtomicUsize::new(0));
            let acc_done = Arc::new(AtomicUsize::new(0));

            for _ in 0..8 {
                let l = acc_listener.clone();
                let miss_p = missing_path.clone();
                let started = Arc::clone(&acc_started);
                let done = Arc::clone(&acc_done);
                let nf = Arc::clone(&not_found_errors);
                let oe = Arc::clone(&other_errors);
                let mig = Arc::clone(&migrations);
                spawn_closure(move || {
                    poison_thread_errno_enoent(&miss_p);
                    let t0 = thread::current().id();
                    started.fetch_add(1, Ordering::Release);
                    match l.accept() {
                        Ok((stream, _)) => {
                            let _ = stream.close();
                        }
                        Err(e) => record_io_err("tcp_accept", &e, &nf, &oe),
                    }
                    if thread::current().id() != t0 {
                        mig.fetch_add(1, Ordering::Relaxed);
                    }
                    done.fetch_add(1, Ordering::Release);
                });
            }

            let d = Instant::now() + Duration::from_secs(10);
            while acc_started.load(Ordering::Acquire) < 8 {
                assert!(Instant::now() < d, "tcp_accept goroutines failed to start");
                thread::sleep(Duration::from_millis(1));
            }
            thread::sleep(Duration::from_millis(10));

            let cli_done = Arc::new(AtomicUsize::new(0));
            for i in 0..8usize {
                let target = if i == 0 && localhost_has_v4 {
                    format!("localhost:{acc_port}")
                } else {
                    acc_addr.clone()
                };
                let use_timeout = i < 2;
                let miss_p = missing_path.clone();
                let done = Arc::clone(&cli_done);
                let nf = Arc::clone(&not_found_errors);
                let oe = Arc::clone(&other_errors);
                spawn_closure(move || {
                    poison_thread_errno_enoent(&miss_p);
                    let res = if use_timeout {
                        MinkTcpStream::connect_timeout(&target, Duration::from_secs(5))
                    } else {
                        MinkTcpStream::connect(&target)
                    };
                    match res {
                        Ok(stream) => {
                            let _ = stream.close();
                        }
                        Err(e) => record_io_err("tcp_connect", &e, &nf, &oe),
                    }
                    done.fetch_add(1, Ordering::Release);
                });
                thread::sleep(Duration::from_millis(2));
            }

            let d = Instant::now() + Duration::from_secs(10);
            while acc_done.load(Ordering::Acquire) < 8 || cli_done.load(Ordering::Acquire) < 8 {
                assert!(
                    Instant::now() < d,
                    "tcp_accept/connect did not finish (acc={}/8, cli={}/8)",
                    acc_done.load(Ordering::Acquire),
                    cli_done.load(Ordering::Acquire)
                );
                thread::sleep(Duration::from_millis(1));
            }
            let _ = acc_listener.close();

            // `ECONNREFUSED` probe on a closed loopback port after `ENOENT` poison + timer migration.
            let closed_probe = std::net::TcpListener::bind("127.0.0.1:0").expect("bind probe");
            let refused_addr = closed_probe.local_addr().expect("probe addr").to_string();
            drop(closed_probe);

            let refused_done = Arc::new(AtomicUsize::new(0));
            for _ in 0..4 {
                let target = refused_addr.clone();
                let miss_p = missing_path.clone();
                let done = Arc::clone(&refused_done);
                let nf = Arc::clone(&not_found_errors);
                let oe = Arc::clone(&other_errors);
                spawn_closure(move || {
                    let mut timer_ch: *mut u8 = ptr::null_mut();
                    let mut frame = OneRootFrame {
                        header: MinkGcFrame {
                            prev: ptr::null_mut(),
                            count: 1,
                        },
                        slots: [MinkGcRootSlot {
                            addr: &mut timer_ch as *mut *mut u8 as *mut u8,
                            desc: &crate::heap::SCALAR_PTR_DESC,
                        }],
                    };
                    unsafe {
                        gc::mink_rt_gc_push_frame(&mut frame.header as *mut MinkGcFrame);
                    }

                    poison_thread_errno_enoent(&miss_p);
                    timer_ch = crate::std_rt::mink_rt_time_after(1);
                    let mut ts: i64 = 0;
                    let _ = unsafe {
                        crate::chan::mink_rt_chan_recv(timer_ch, &mut ts as *mut i64 as *mut u8)
                    };

                    match MinkTcpStream::connect_timeout(&target, Duration::from_secs(2)) {
                        Ok(s) => {
                            let _ = s.close();
                            oe.lock()
                                .expect("err log poisoned")
                                .push("tcp_connect_refused unexpectedly connected".to_owned());
                        }
                        Err(e) => {
                            if e.kind() == io::ErrorKind::NotFound {
                                record_io_err("tcp_connect_refused", &e, &nf, &oe);
                            } else if e.kind() != io::ErrorKind::ConnectionRefused {
                                record_io_err("tcp_connect_refused_kind", &e, &nf, &oe);
                            }
                        }
                    }

                    gc::mink_rt_gc_pop_frame();
                    done.fetch_add(1, Ordering::Release);
                });
            }

            let d = Instant::now() + Duration::from_secs(10);
            while refused_done.load(Ordering::Acquire) < 4 {
                assert!(Instant::now() < d, "tcp_connect_refused did not finish");
                thread::sleep(Duration::from_millis(1));
            }
        }

        // Sub-scenario 3: `MinkTcpStream::write` & `write_all` backpressure `EAGAIN` + migration.
        {
            let wr_listener = MinkTcpListener::bind("127.0.0.1:0").expect("bind write listener");
            let wr_addr = wr_listener.local_addr().to_string();
            let chunk = Arc::new(vec![0xA5u8; 256 * 1024]);
            let before_w = netpoll_stats().parked_writes;

            let peer_draining = Arc::new(AtomicBool::new(false));
            let writers_done = Arc::new(AtomicUsize::new(0));
            let readers_done = Arc::new(AtomicUsize::new(0));
            let mut servers = Vec::with_capacity(2);
            let mut written_totals = Vec::with_capacity(2);
            let mut read_totals = Vec::with_capacity(2);

            for _ in 0..2 {
                let client = MinkTcpStream::connect(&wr_addr).expect("connect write pair");
                let (server, _) = wr_listener.accept().expect("accept write pair");
                let w_total = Arc::new(AtomicUsize::new(0));
                let r_total = Arc::new(AtomicUsize::new(0));
                servers.push(server);
                written_totals.push(Arc::clone(&w_total));
                read_totals.push(Arc::clone(&r_total));

                let chunk_w = Arc::clone(&chunk);
                let draining = Arc::clone(&peer_draining);
                let done = Arc::clone(&writers_done);
                let miss_p = missing_path.clone();
                let nf = Arc::clone(&not_found_errors);
                let oe = Arc::clone(&other_errors);
                let mig = Arc::clone(&migrations);
                spawn_closure(move || {
                    poison_thread_errno_enoent(&miss_p);
                    let t0 = thread::current().id();
                    let mut total = 0usize;
                    let mut post_drain_writes = 0usize;
                    for _ in 0..256 {
                        let draining_now = draining.load(Ordering::Acquire);
                        if let Err(e) = client.write_all(&chunk_w) {
                            record_io_err("tcp_write_all", &e, &nf, &oe);
                            break;
                        }
                        total += chunk_w.len();
                        if draining_now {
                            post_drain_writes += 1;
                            if post_drain_writes >= 1 {
                                break;
                            }
                        }
                    }
                    w_total.store(total, Ordering::Release);
                    if thread::current().id() != t0 {
                        mig.fetch_add(1, Ordering::Relaxed);
                    }
                    let _ = client.close();
                    done.fetch_add(1, Ordering::Release);
                });
            }

            // Wait briefly for kernel send buffers to fill and park writers in `wait_write`.
            let park_deadline = Instant::now() + Duration::from_millis(200);
            while netpoll_stats().parked_writes == before_w
                && writers_done.load(Ordering::Acquire) < 2
                && Instant::now() < park_deadline
            {
                thread::sleep(Duration::from_millis(1));
            }
            peer_draining.store(true, Ordering::Release);

            for (server, r_total) in servers.into_iter().zip(read_totals.iter().cloned()) {
                let done = Arc::clone(&readers_done);
                let miss_p = missing_path.clone();
                let nf = Arc::clone(&not_found_errors);
                let oe = Arc::clone(&other_errors);
                spawn_closure(move || {
                    poison_thread_errno_enoent(&miss_p);
                    let mut scratch = vec![0u8; 64 * 1024];
                    let mut total = 0usize;
                    loop {
                        match server.read(&mut scratch) {
                            Ok(0) => break,
                            Ok(n) => total += n,
                            Err(e) => {
                                record_io_err("tcp_write_peer_read", &e, &nf, &oe);
                                break;
                            }
                        }
                    }
                    r_total.store(total, Ordering::Release);
                    let _ = server.close();
                    done.fetch_add(1, Ordering::Release);
                });
            }

            let d = Instant::now() + Duration::from_secs(10);
            while writers_done.load(Ordering::Acquire) < 2
                || readers_done.load(Ordering::Acquire) < 2
            {
                assert!(
                    Instant::now() < d,
                    "tcp_write_all backpressure did not finish (w={}/2, r={}/2)",
                    writers_done.load(Ordering::Acquire),
                    readers_done.load(Ordering::Acquire)
                );
                thread::sleep(Duration::from_millis(1));
            }
            for (wt, rt) in written_totals.iter().zip(read_totals.iter()) {
                assert_eq!(
                    rt.load(Ordering::Acquire),
                    wt.load(Ordering::Acquire),
                    "tcp_write_all byte count mismatch"
                );
            }
            let _ = wr_listener.close();
        }

        // Sub-scenario 4: `MinkUdpSocket::recv_from` & `send_to` (4 shared-receiver pairs = 8
        // receivers + 8 sends + family-matched `localhost` DNS `send_to`).
        {
            let mut rx_socks = Vec::with_capacity(4);
            let mut rx_addrs = Vec::with_capacity(4);
            for _ in 0..4 {
                let s = MinkUdpSocket::bind("127.0.0.1:0").expect("bind udp rx");
                rx_addrs.push(s.local_addr().to_string());
                rx_socks.push(s);
            }
            let tx_sock = MinkUdpSocket::bind("127.0.0.1:0").expect("bind udp tx");

            let udp_started = Arc::new(AtomicUsize::new(0));
            let udp_done = Arc::new(AtomicUsize::new(0));
            for sock in &rx_socks {
                for _ in 0..2 {
                    let s = sock.clone();
                    let miss_p = missing_path.clone();
                    let started = Arc::clone(&udp_started);
                    let done = Arc::clone(&udp_done);
                    let nf = Arc::clone(&not_found_errors);
                    let oe = Arc::clone(&other_errors);
                    let mig = Arc::clone(&migrations);
                    spawn_closure(move || {
                        poison_thread_errno_enoent(&miss_p);
                        let t0 = thread::current().id();
                        started.fetch_add(1, Ordering::Release);
                        let mut buf = [0u8; 64];
                        match s.recv_from(&mut buf) {
                            Ok((n, _)) if &buf[..n] == b"udp-lto-ping" => {}
                            Ok((n, _)) => {
                                oe.lock()
                                    .expect("err log poisoned")
                                    .push(format!("udp_recv_from unexpected payload len={n}"));
                            }
                            Err(e) => record_io_err("udp_recv_from", &e, &nf, &oe),
                        }
                        if thread::current().id() != t0 {
                            mig.fetch_add(1, Ordering::Relaxed);
                        }
                        done.fetch_add(1, Ordering::Release);
                    });
                }
            }

            let d = Instant::now() + Duration::from_secs(10);
            while udp_started.load(Ordering::Acquire) < 8 {
                assert!(Instant::now() < d, "udp_recv goroutines failed to start");
                thread::sleep(Duration::from_millis(1));
            }
            thread::sleep(Duration::from_millis(10));

            let udp_sent = Arc::new(AtomicUsize::new(0));
            for wave in 0..2 {
                for target in &rx_addrs {
                    let tx = tx_sock.clone();
                    let dst = target.clone();
                    let miss_p = missing_path.clone();
                    let sent = Arc::clone(&udp_sent);
                    let nf = Arc::clone(&not_found_errors);
                    let oe = Arc::clone(&other_errors);
                    spawn_closure(move || {
                        poison_thread_errno_enoent(&miss_p);
                        if let Err(e) = tx.send_to(b"udp-lto-ping", &dst) {
                            record_io_err("udp_send_to", &e, &nf, &oe);
                        }
                        sent.fetch_add(1, Ordering::Release);
                    });
                }
                if wave == 0 {
                    thread::sleep(Duration::from_millis(3));
                }
            }

            let d = Instant::now() + Duration::from_secs(10);
            while udp_done.load(Ordering::Acquire) < 8 || udp_sent.load(Ordering::Acquire) < 8 {
                assert!(
                    Instant::now() < d,
                    "udp recv/send did not finish (rx={}/8, tx={}/8)",
                    udp_done.load(Ordering::Acquire),
                    udp_sent.load(Ordering::Acquire)
                );
                thread::sleep(Duration::from_millis(1));
            }
            for s in rx_socks {
                let _ = s.close();
            }
            let _ = tx_sock.close();

            // Family-matched `localhost` DNS resolution path in `MinkUdpSocket::send_to`.
            if let Some(local_ip) = ("localhost", 0u16)
                .to_socket_addrs()
                .ok()
                .and_then(|mut it| it.next())
                .map(|a| a.ip())
            {
                let bind_addr = SocketAddr::new(local_ip, 0).to_string();
                if let (Ok(dns_rx), Ok(dns_tx)) = (
                    MinkUdpSocket::bind(&bind_addr),
                    MinkUdpSocket::bind(&bind_addr),
                ) {
                    let port = dns_rx.local_addr().port();
                    let dns_target = format!("localhost:{port}");
                    let dns_done = Arc::new(AtomicBool::new(false));
                    let dns_done_cb = Arc::clone(&dns_done);
                    let miss_p = missing_path.clone();
                    let nf = Arc::clone(&not_found_errors);
                    let oe = Arc::clone(&other_errors);
                    spawn_closure(move || {
                        poison_thread_errno_enoent(&miss_p);
                        if let Err(e) = dns_tx.send_to(b"udp-dns-ok", &dns_target) {
                            record_io_err("udp_send_to_localhost", &e, &nf, &oe);
                        }
                        let _ = dns_tx.close();
                        dns_done_cb.store(true, Ordering::Release);
                    });
                    let mut buf = [0u8; 32];
                    dns_rx
                        .set_read_deadline(Some(Instant::now() + Duration::from_secs(5)))
                        .expect("set dns udp deadline");
                    match dns_rx.recv_from(&mut buf) {
                        Ok((n, _)) if &buf[..n] == b"udp-dns-ok" => {}
                        Ok((n, _)) => {
                            other_errors
                                .lock()
                                .expect("err log poisoned")
                                .push(format!("udp_dns unexpected len={n}"));
                        }
                        Err(e) => {
                            record_io_err("udp_dns_recv", &e, &not_found_errors, &other_errors);
                        }
                    }
                    let d = Instant::now() + Duration::from_secs(5);
                    while !dns_done.load(Ordering::Acquire) {
                        assert!(Instant::now() < d, "udp localhost sender did not finish");
                        thread::sleep(Duration::from_millis(1));
                    }
                    let _ = dns_rx.close();
                }
            }
        }

        // Shutdown background poisoners and wait cleanly for all goroutines.
        stop_poisoners.store(true, Ordering::Release);
        let d = Instant::now() + Duration::from_secs(10);
        while poisoners_done.load(Ordering::Acquire) < num_poisoners
            || !fs_bind_done.load(Ordering::Acquire)
        {
            assert!(
                Instant::now() < d,
                "background goroutines did not finish (poisoners={}/{num_poisoners}, fs_bind={})",
                poisoners_done.load(Ordering::Acquire),
                fs_bind_done.load(Ordering::Acquire)
            );
            thread::sleep(Duration::from_millis(1));
        }

        let after = netpoll_stats();
        let nf_hits = not_found_errors.load(Ordering::Acquire);
        let errs = other_errors.lock().expect("err log poisoned");
        assert_eq!(
            nf_hits, 0,
            "cross-thread ENOENT corruption detected under migration/LTO: {errs:?}"
        );
        assert!(
            errs.is_empty(),
            "unexpected errors during migrated net/fs LTO test: {errs:?}"
        );
        assert!(
            migrations.load(Ordering::Acquire) > 0,
            "expected goroutines to migrate across worker threads during net/fs test"
        );
        assert!(
            after.parked_reads > before.parked_reads,
            "expected parked_reads to grow ({} -> {})",
            before.parked_reads,
            after.parked_reads
        );
        assert!(
            after.parked_writes > before.parked_writes,
            "expected parked_writes to grow ({} -> {})",
            before.parked_writes,
            after.parked_writes
        );
    }
}
