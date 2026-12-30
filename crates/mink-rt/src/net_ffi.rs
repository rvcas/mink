//! C ABI runtime intrinsics backing Mink's `std/net` package.
//!
//! All blocking TCP/UDP operations delegate to [`crate::net`] (`MinkTcpListener`,
//! `MinkTcpStream`, `MinkUdpSocket`), which are integrated with Mink's epoll/kqueue
//! netpoller and M:N goroutine scheduler. Handle tables clone cheap `Arc`-backed
//! handles and drop the table lock BEFORE performing any blocking I/O.

use std::collections::{HashMap, HashSet};
use std::net::ToSocketAddrs;
use std::ptr;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{OnceLock, RwLock};
use std::time::{Duration, Instant};

use crate::gc::{ActiveMutatorGuard, mink_rt_write_barrier};
use crate::heap::{PtrBitmap, alloc_array_bytes};
use crate::net::{MinkTcpListener, MinkTcpStream, MinkUdpSocket};
use crate::sched::SyscallGuard;
use crate::slice::MinkSlice;
use crate::std_rt::{alloc_mink_string, write_mink_string};
use crate::string::MinkString;

static NEXT_HANDLE_ID: AtomicI64 = AtomicI64::new(1);

fn next_id() -> i64 {
    NEXT_HANDLE_ID.fetch_add(1, Ordering::Relaxed)
}

static TCP_LISTENERS: OnceLock<RwLock<HashMap<i64, MinkTcpListener>>> = OnceLock::new();
static TCP_STREAMS: OnceLock<RwLock<HashMap<i64, MinkTcpStream>>> = OnceLock::new();
static UDP_SOCKETS: OnceLock<RwLock<HashMap<i64, MinkUdpSocket>>> = OnceLock::new();

fn listeners() -> &'static RwLock<HashMap<i64, MinkTcpListener>> {
    TCP_LISTENERS.get_or_init(|| RwLock::new(HashMap::new()))
}

fn streams() -> &'static RwLock<HashMap<i64, MinkTcpStream>> {
    TCP_STREAMS.get_or_init(|| RwLock::new(HashMap::new()))
}

fn udps() -> &'static RwLock<HashMap<i64, MinkUdpSocket>> {
    UDP_SOCKETS.get_or_init(|| RwLock::new(HashMap::new()))
}

fn decode_deadline(val: i64) -> Option<Instant> {
    if val <= 0 {
        None
    } else if val >= 1_000_000_000_000 {
        let now_ms = crate::std_rt::mink_rt_time_now();
        let diff = val - now_ms;
        if diff <= 0 {
            let now = Instant::now();
            Some(now.checked_sub(Duration::from_millis(1)).unwrap_or(now))
        } else {
            Some(Instant::now() + Duration::from_millis(diff as u64))
        }
    } else {
        Some(Instant::now() + Duration::from_millis(val as u64))
    }
}

unsafe fn set_err(out_err: *mut MinkString, msg: &str) {
    let s = alloc_mink_string(msg);
    unsafe { write_mink_string(out_err, s) };
}

// ============================================================================
// TCP Listener intrinsics
// ============================================================================

/// Binds a non-blocking TCP listener at `addr`. Returns handle id (`> 0`) or `-1` on error.
///
/// # Safety
/// `addr` and `out_err` must be valid [`MinkString`] pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_net_tcp_listen(
    addr: *const MinkString,
    out_err: *mut MinkString,
) -> i64 {
    let _mutator = ActiveMutatorGuard::enter();
    let addr_owned = String::from_utf8_lossy(unsafe { (*addr).as_bytes() }).into_owned();
    match MinkTcpListener::bind(&addr_owned) {
        Ok(ln) => {
            let id = next_id();
            listeners()
                .write()
                .expect("tcp listeners lock poisoned")
                .insert(id, ln);
            id
        }
        Err(e) => {
            unsafe { set_err(out_err, &e.to_string()) };
            -1
        }
    }
}

/// Accepts an incoming TCP connection on listener `id`. Returns stream handle id (`> 0`) or `-1`.
///
/// # Safety
/// `out_err` must be a valid writable [`MinkString`] pointer.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_net_tcp_accept(id: i64, out_err: *mut MinkString) -> i64 {
    let _mutator = ActiveMutatorGuard::enter();
    let ln = {
        listeners()
            .read()
            .expect("tcp listeners lock poisoned")
            .get(&id)
            .cloned()
    };
    let Some(ln) = ln else {
        unsafe { set_err(out_err, "use of closed network connection") };
        return -1;
    };
    match ln.accept() {
        Ok((stream, _peer)) => {
            let conn_id = next_id();
            streams()
                .write()
                .expect("tcp streams lock poisoned")
                .insert(conn_id, stream);
            conn_id
        }
        Err(e) => {
            unsafe { set_err(out_err, &e.to_string()) };
            -1
        }
    }
}

/// Writes the local address string of TCP listener `id` to `*out`.
///
/// # Safety
/// `out` must be a valid writable [`MinkString`] pointer.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_net_tcp_listener_addr(id: i64, out: *mut MinkString) {
    let _mutator = ActiveMutatorGuard::enter();
    let addr_str = {
        listeners()
            .read()
            .expect("tcp listeners lock poisoned")
            .get(&id)
            .map(|ln| ln.local_addr().to_string())
            .unwrap_or_default()
    };
    let s = alloc_mink_string(&addr_str);
    unsafe { write_mink_string(out, s) };
}

/// Sets or clears the accept deadline (`delta_ms < 0` clears) on TCP listener `id`.
/// Returns `1` on success, `0` on failure.
///
/// # Safety
/// `out_err` must be a valid writable [`MinkString`] pointer.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_net_tcp_listener_set_deadline(
    id: i64,
    delta_ms: i64,
    out_err: *mut MinkString,
) -> u8 {
    let _mutator = ActiveMutatorGuard::enter();
    let ln = {
        listeners()
            .read()
            .expect("tcp listeners lock poisoned")
            .get(&id)
            .cloned()
    };
    let Some(ln) = ln else {
        unsafe { set_err(out_err, "use of closed network connection") };
        return 0;
    };
    match ln.set_deadline(decode_deadline(delta_ms)) {
        Ok(()) => 1,
        Err(e) => {
            unsafe { set_err(out_err, &e.to_string()) };
            0
        }
    }
}

/// Closes TCP listener `id`. Returns `1` on success, `0` on failure.
///
/// # Safety
/// `out_err` must be a valid writable [`MinkString`] pointer.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_net_tcp_listener_close(id: i64, out_err: *mut MinkString) -> u8 {
    let _mutator = ActiveMutatorGuard::enter();
    let ln = {
        listeners()
            .write()
            .expect("tcp listeners lock poisoned")
            .remove(&id)
    };
    let Some(ln) = ln else {
        unsafe { set_err(out_err, "use of closed network connection") };
        return 0;
    };
    match ln.close() {
        Ok(()) => 1,
        Err(e) => {
            unsafe { set_err(out_err, &e.to_string()) };
            0
        }
    }
}

// ============================================================================
// TCP Stream intrinsics
// ============================================================================

/// Connects to TCP `addr` (with optional `timeout_ms > 0`). Returns handle id (`> 0`) or `-1`.
///
/// # Safety
/// `addr` and `out_err` must be valid [`MinkString`] pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_net_tcp_dial(
    addr: *const MinkString,
    timeout_ms: i64,
    out_err: *mut MinkString,
) -> i64 {
    let _mutator = ActiveMutatorGuard::enter();
    let addr_owned = String::from_utf8_lossy(unsafe { (*addr).as_bytes() }).into_owned();
    let res = if timeout_ms > 0 {
        MinkTcpStream::connect_timeout(&addr_owned, Duration::from_millis(timeout_ms as u64))
    } else {
        MinkTcpStream::connect(&addr_owned)
    };
    match res {
        Ok(stream) => {
            let id = next_id();
            streams()
                .write()
                .expect("tcp streams lock poisoned")
                .insert(id, stream);
            id
        }
        Err(e) => {
            unsafe { set_err(out_err, &e.to_string()) };
            -1
        }
    }
}

/// Reads up to `max_bytes` from TCP stream `id` into `*out_data`.
/// Returns `1` on success (empty `*out_data` indicates EOF), `0` on failure (`*out_err` set).
///
/// # Safety
/// `out_data` and `out_err` must be valid writable [`MinkString`] pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_net_tcp_read(
    id: i64,
    max_bytes: i64,
    out_data: *mut MinkString,
    out_err: *mut MinkString,
) -> u8 {
    let _mutator = ActiveMutatorGuard::enter();
    if max_bytes <= 0 {
        let empty = alloc_mink_string("");
        unsafe { write_mink_string(out_data, empty) };
        return 1;
    }
    let stream = {
        streams()
            .read()
            .expect("tcp streams lock poisoned")
            .get(&id)
            .cloned()
    };
    let Some(stream) = stream else {
        unsafe { set_err(out_err, "use of closed network connection") };
        return 0;
    };
    let cap = (max_bytes as usize).min(1024 * 1024);
    let mut buf = vec![0u8; cap];
    match stream.read(&mut buf) {
        Ok(n) => {
            let data = &buf[..n];
            let s = alloc_raw_mink_bytes(data);
            unsafe { write_mink_string(out_data, s) };
            1
        }
        Err(e) => {
            unsafe { set_err(out_err, &e.to_string()) };
            0
        }
    }
}

/// Writes all bytes of `data` to TCP stream `id`. Returns bytes written (`>= 0`) or `-1` on error.
///
/// # Safety
/// `data` and `out_err` must be valid [`MinkString`] pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_net_tcp_write(
    id: i64,
    data: *const MinkString,
    out_err: *mut MinkString,
) -> i64 {
    let _mutator = ActiveMutatorGuard::enter();
    let bytes = unsafe { (*data).as_bytes() }.to_vec();
    let stream = {
        streams()
            .read()
            .expect("tcp streams lock poisoned")
            .get(&id)
            .cloned()
    };
    let Some(stream) = stream else {
        unsafe { set_err(out_err, "use of closed network connection") };
        return -1;
    };
    match stream.write_all(&bytes) {
        Ok(()) => bytes.len() as i64,
        Err(e) => {
            unsafe { set_err(out_err, &e.to_string()) };
            -1
        }
    }
}

/// Writes the local address of TCP stream `id` to `*out`.
///
/// # Safety
/// `out` must be a valid writable [`MinkString`] pointer.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_net_tcp_local_addr(id: i64, out: *mut MinkString) {
    let _mutator = ActiveMutatorGuard::enter();
    let addr_str = {
        streams()
            .read()
            .expect("tcp streams lock poisoned")
            .get(&id)
            .map(|s| s.local_addr().to_string())
            .unwrap_or_default()
    };
    let s = alloc_mink_string(&addr_str);
    unsafe { write_mink_string(out, s) };
}

/// Writes the remote peer address of TCP stream `id` to `*out`.
///
/// # Safety
/// `out` must be a valid writable [`MinkString`] pointer.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_net_tcp_peer_addr(id: i64, out: *mut MinkString) {
    let _mutator = ActiveMutatorGuard::enter();
    let addr_str = {
        streams()
            .read()
            .expect("tcp streams lock poisoned")
            .get(&id)
            .map(|s| s.peer_addr().to_string())
            .unwrap_or_default()
    };
    let s = alloc_mink_string(&addr_str);
    unsafe { write_mink_string(out, s) };
}

/// Sets or clears deadline on TCP stream `id`. `kind`: `0` = both, `1` = read, `2` = write.
///
/// # Safety
/// `out_err` must be a valid writable [`MinkString`] pointer.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_net_tcp_set_deadline(
    id: i64,
    kind: i64,
    delta_ms: i64,
    out_err: *mut MinkString,
) -> u8 {
    let _mutator = ActiveMutatorGuard::enter();
    let stream = {
        streams()
            .read()
            .expect("tcp streams lock poisoned")
            .get(&id)
            .cloned()
    };
    let Some(stream) = stream else {
        unsafe { set_err(out_err, "use of closed network connection") };
        return 0;
    };
    let dl = decode_deadline(delta_ms);
    let res = match kind {
        1 => stream.set_read_deadline(dl),
        2 => stream.set_write_deadline(dl),
        _ => stream.set_deadline(dl),
    };
    match res {
        Ok(()) => 1,
        Err(e) => {
            unsafe { set_err(out_err, &e.to_string()) };
            0
        }
    }
}

/// Closes TCP stream `id`. Returns `1` on success, `0` on failure.
///
/// # Safety
/// `out_err` must be a valid writable [`MinkString`] pointer.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_net_tcp_close(id: i64, out_err: *mut MinkString) -> u8 {
    let _mutator = ActiveMutatorGuard::enter();
    let stream = {
        streams()
            .write()
            .expect("tcp streams lock poisoned")
            .remove(&id)
    };
    let Some(stream) = stream else {
        unsafe { set_err(out_err, "use of closed network connection") };
        return 0;
    };
    match stream.close() {
        Ok(()) => 1,
        Err(e) => {
            unsafe { set_err(out_err, &e.to_string()) };
            0
        }
    }
}

// ============================================================================
// UDP Socket intrinsics
// ============================================================================

/// Binds a non-blocking UDP socket at `addr`. Returns handle id (`> 0`) or `-1` on error.
///
/// # Safety
/// `addr` and `out_err` must be valid [`MinkString`] pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_net_udp_bind(
    addr: *const MinkString,
    out_err: *mut MinkString,
) -> i64 {
    let _mutator = ActiveMutatorGuard::enter();
    let addr_owned = String::from_utf8_lossy(unsafe { (*addr).as_bytes() }).into_owned();
    match MinkUdpSocket::bind(&addr_owned) {
        Ok(sock) => {
            let id = next_id();
            udps()
                .write()
                .expect("udp sockets lock poisoned")
                .insert(id, sock);
            id
        }
        Err(e) => {
            unsafe { set_err(out_err, &e.to_string()) };
            -1
        }
    }
}

/// Receives a UDP datagram up to `max_bytes` into `*out_data` and sender addr into `*out_addr`.
/// Returns `1` on success, `0` on failure (`*out_err` set).
///
/// # Safety
/// `out_data`, `out_addr`, and `out_err` must be valid writable [`MinkString`] pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_net_udp_recv_from(
    id: i64,
    max_bytes: i64,
    out_data: *mut MinkString,
    out_addr: *mut MinkString,
    out_err: *mut MinkString,
) -> u8 {
    let _mutator = ActiveMutatorGuard::enter();
    let sock = {
        udps()
            .read()
            .expect("udp sockets lock poisoned")
            .get(&id)
            .cloned()
    };
    let Some(sock) = sock else {
        unsafe { set_err(out_err, "use of closed network connection") };
        return 0;
    };
    let cap = (max_bytes.max(1) as usize).min(65536);
    let mut buf = vec![0u8; cap];
    match sock.recv_from(&mut buf) {
        Ok((n, peer)) => {
            let s = alloc_raw_mink_bytes(&buf[..n]);
            let a = alloc_mink_string(&peer.to_string());
            unsafe {
                write_mink_string(out_data, s);
                write_mink_string(out_addr, a);
            }
            1
        }
        Err(e) => {
            unsafe { set_err(out_err, &e.to_string()) };
            0
        }
    }
}

/// Sends a UDP datagram to `addr`. Returns bytes sent (`>= 0`) or `-1` on error.
///
/// # Safety
/// `data`, `addr`, and `out_err` must be valid [`MinkString`] pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_net_udp_send_to(
    id: i64,
    data: *const MinkString,
    addr: *const MinkString,
    out_err: *mut MinkString,
) -> i64 {
    let _mutator = ActiveMutatorGuard::enter();
    let bytes = unsafe { (*data).as_bytes() }.to_vec();
    let addr_owned = String::from_utf8_lossy(unsafe { (*addr).as_bytes() }).into_owned();
    let sock = {
        udps()
            .read()
            .expect("udp sockets lock poisoned")
            .get(&id)
            .cloned()
    };
    let Some(sock) = sock else {
        unsafe { set_err(out_err, "use of closed network connection") };
        return -1;
    };
    match sock.send_to(&bytes, &addr_owned) {
        Ok(n) => n as i64,
        Err(e) => {
            unsafe { set_err(out_err, &e.to_string()) };
            -1
        }
    }
}

/// Writes the local address of UDP socket `id` to `*out`.
///
/// # Safety
/// `out` must be a valid writable [`MinkString`] pointer.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_net_udp_local_addr(id: i64, out: *mut MinkString) {
    let _mutator = ActiveMutatorGuard::enter();
    let addr_str = {
        udps()
            .read()
            .expect("udp sockets lock poisoned")
            .get(&id)
            .map(|s| s.local_addr().to_string())
            .unwrap_or_default()
    };
    let s = alloc_mink_string(&addr_str);
    unsafe { write_mink_string(out, s) };
}

/// Sets or clears deadline on UDP socket `id`. `kind`: `0` = both, `1` = read, `2` = write.
///
/// # Safety
/// `out_err` must be a valid writable [`MinkString`] pointer.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_net_udp_set_deadline(
    id: i64,
    kind: i64,
    delta_ms: i64,
    out_err: *mut MinkString,
) -> u8 {
    let _mutator = ActiveMutatorGuard::enter();
    let sock = {
        udps()
            .read()
            .expect("udp sockets lock poisoned")
            .get(&id)
            .cloned()
    };
    let Some(sock) = sock else {
        unsafe { set_err(out_err, "use of closed network connection") };
        return 0;
    };
    let dl = decode_deadline(delta_ms);
    let res = match kind {
        1 => sock.set_read_deadline(dl),
        2 => sock.set_write_deadline(dl),
        _ => sock.set_deadline(dl),
    };
    match res {
        Ok(()) => 1,
        Err(e) => {
            unsafe { set_err(out_err, &e.to_string()) };
            0
        }
    }
}

/// Closes UDP socket `id`. Returns `1` on success, `0` on failure.
///
/// # Safety
/// `out_err` must be a valid writable [`MinkString`] pointer.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_net_udp_close(id: i64, out_err: *mut MinkString) -> u8 {
    let _mutator = ActiveMutatorGuard::enter();
    let sock = {
        udps()
            .write()
            .expect("udp sockets lock poisoned")
            .remove(&id)
    };
    let Some(sock) = sock else {
        unsafe { set_err(out_err, "use of closed network connection") };
        return 0;
    };
    match sock.close() {
        Ok(()) => 1,
        Err(e) => {
            unsafe { set_err(out_err, &e.to_string()) };
            0
        }
    }
}

// ============================================================================
// DNS Lookup intrinsic
// ============================================================================

#[inline(never)]
fn std_lookup_host(host: &str) -> Result<Vec<String>, String> {
    let addrs = (host, 0u16).to_socket_addrs().map_err(|e| e.to_string())?;
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for sa in addrs {
        let ip = sa.ip().to_string();
        if seen.insert(ip.clone()) {
            out.push(ip);
        }
    }
    Ok(out)
}

/// Resolves `host` to a slice of unique IP address strings (`std/net.LookupHost`).
///
/// # Safety
/// `host`, `out_err`, and `out` must be valid pointers.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn mink_rt_net_lookup_host(
    host: *const MinkString,
    out_err: *mut MinkString,
    out: *mut MinkSlice,
) {
    let _mutator = ActiveMutatorGuard::enter();
    let host_owned = String::from_utf8_lossy(unsafe { (*host).as_bytes() }).into_owned();
    let res = {
        let _guard = SyscallGuard::enter();
        std_lookup_host(&host_owned)
    };
    let addrs = match res {
        Ok(v) => v,
        Err(err) => {
            unsafe { set_err(out_err, &err) };
            if !out.is_null() {
                unsafe {
                    mink_rt_write_barrier(out as *mut *mut u8, ptr::null_mut());
                    *out = MinkSlice {
                        ptr: ptr::null_mut(),
                        len: 0,
                        cap: 0,
                    };
                }
            }
            return;
        }
    };
    let n = addrs.len();
    if n == 0 {
        if !out.is_null() {
            unsafe {
                mink_rt_write_barrier(out as *mut *mut u8, ptr::null_mut());
                *out = MinkSlice {
                    ptr: ptr::null_mut(),
                    len: 0,
                    cap: 0,
                };
            }
        }
        return;
    }
    let elem_size = std::mem::size_of::<MinkString>();
    let buf = alloc_array_bytes(n * elem_size, 8, elem_size, PtrBitmap::Inline(1));
    let slot_ptr = buf as *mut MinkString;
    for (i, ip) in addrs.iter().enumerate() {
        let s = alloc_mink_string(ip);
        unsafe { write_mink_string(slot_ptr.add(i), s) };
    }
    if !out.is_null() {
        unsafe {
            mink_rt_write_barrier(out as *mut *mut u8, buf);
            *out = MinkSlice {
                ptr: buf,
                len: n as i64,
                cap: n as i64,
            };
        }
    }
}

/// Allocates a GC-managed [`MinkString`] from arbitrary raw bytes (binary-safe for network I/O).
fn alloc_raw_mink_bytes(bytes: &[u8]) -> MinkString {
    if bytes.is_empty() {
        return MinkString {
            ptr: ptr::null(),
            len: 0,
        };
    }
    let buf = crate::heap::mink_rt_alloc(bytes.len(), 1, ptr::null());
    unsafe {
        ptr::copy_nonoverlapping(bytes.as_ptr(), buf, bytes.len());
    }
    MinkString {
        ptr: buf,
        len: bytes.len() as i64,
    }
}
