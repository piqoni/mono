//go:build darwin || linux || freebsd || netbsd || openbsd

package ui

import (
	"os"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/sys/unix"
)

// EscapeWatcher temporarily switches a TTY stdin into non-canonical no-echo mode
// (keeping ISIG/OPOST intact so Ctrl-C and newlines still work normally) and
// invokes onEscape when the user presses a bare Escape key while a turn is running.
type EscapeWatcher struct {
	fd     int
	orig   *unix.Termios
	raw    unix.Termios
	active bool

	ioMu    sync.Mutex
	paused  atomic.Bool
	stopped atomic.Bool
	done    chan struct{}
	once    sync.Once
}

// StartEscapeWatcher starts watching stdin for a bare Escape keypress.
// If stdin is not a TTY, it returns a safe no-op watcher.
func StartEscapeWatcher(stdin *os.File, onEscape func()) *EscapeWatcher {
	if stdin == nil || onEscape == nil {
		return &EscapeWatcher{}
	}
	fd := int(stdin.Fd())
	orig, err := unix.IoctlGetTermios(fd, ioctlGetTermios)
	if err != nil {
		return &EscapeWatcher{}
	}

	raw := *orig
	// Disable canonical line buffering and echo, but keep ISIG (Ctrl-C/Ctrl-Z)
	// and OPOST (\n -> \r\n output processing) enabled.
	raw.Lflag &^= unix.ICANON | unix.ECHO
	raw.Cc[unix.VMIN] = 0
	raw.Cc[unix.VTIME] = 0
	if err := unix.IoctlSetTermios(fd, ioctlSetTermios, &raw); err != nil {
		return &EscapeWatcher{}
	}

	w := &EscapeWatcher{
		fd:     fd,
		orig:   orig,
		raw:    raw,
		active: true,
		done:   make(chan struct{}),
	}
	go w.loop(onEscape)
	return w
}

func (w *EscapeWatcher) loop(onEscape func()) {
	defer close(w.done)

	var buf [1]byte
	for !w.stopped.Load() {
		if w.paused.Load() {
			time.Sleep(20 * time.Millisecond)
			continue
		}

		w.ioMu.Lock()
		if w.stopped.Load() || w.paused.Load() {
			w.ioMu.Unlock()
			continue
		}
		pfds := []unix.PollFd{{Fd: int32(w.fd), Events: unix.POLLIN}}
		n, err := unix.Poll(pfds, 35)
		if err != nil || n <= 0 || pfds[0].Revents&unix.POLLIN == 0 {
			w.ioMu.Unlock()
			continue
		}
		rn, rErr := unix.Read(w.fd, buf[:])
		if rErr != nil || rn != 1 {
			w.ioMu.Unlock()
			continue
		}
		if buf[0] != 0x1b {
			w.ioMu.Unlock()
			continue
		}

		// Bare Escape vs ANSI sequence (arrow keys send 0x1b '[' 'A' within <5ms).
		seqFds := []unix.PollFd{{Fd: int32(w.fd), Events: unix.POLLIN}}
		sn, sErr := unix.Poll(seqFds, 30)
		if sErr == nil && sn > 0 && seqFds[0].Revents&unix.POLLIN != 0 {
			var next [1]byte
			nr, _ := unix.Read(w.fd, next[:])
			if nr == 1 && next[0] == 0x1b {
				// Double-Escape press: treat as immediate interrupt.
				w.ioMu.Unlock()
				onEscape()
				return
			}
			// Drain remaining bytes of an escape sequence (e.g., arrow key).
			for i := 0; i < 16; i++ {
				dn, dErr := unix.Poll(seqFds, 5)
				if dErr != nil || dn <= 0 || seqFds[0].Revents&unix.POLLIN == 0 {
					break
				}
				var discard [1]byte
				if r, _ := unix.Read(w.fd, discard[:]); r <= 0 {
					break
				}
			}
			w.ioMu.Unlock()
			continue
		}
		w.ioMu.Unlock()
		onEscape()
		return
	}
}

// Pause temporarily restores cooked/echo mode (e.g. while prompting for tool confirmation).
func (w *EscapeWatcher) Pause() {
	if w == nil || !w.active || w.stopped.Load() {
		return
	}
	w.paused.Store(true)
	w.ioMu.Lock()
	_ = unix.IoctlSetTermios(w.fd, ioctlSetTermios, w.orig)
	w.ioMu.Unlock()
}

// Resume re-enables non-canonical Escape watching after Pause.
func (w *EscapeWatcher) Resume() {
	if w == nil || !w.active || w.stopped.Load() {
		return
	}
	w.ioMu.Lock()
	if !w.stopped.Load() {
		_ = unix.IoctlSetTermios(w.fd, ioctlSetTermios, &w.raw)
		w.paused.Store(false)
	}
	w.ioMu.Unlock()
}

// Stop terminates the background watcher and restores original terminal settings
// before returning, guaranteeing no goroutine remains reading from stdin.
func (w *EscapeWatcher) Stop() {
	if w == nil || !w.active {
		return
	}
	w.once.Do(func() {
		w.stopped.Store(true)
		<-w.done
		w.ioMu.Lock()
		_ = unix.IoctlSetTermios(w.fd, ioctlSetTermios, w.orig)
		w.ioMu.Unlock()
	})
}
