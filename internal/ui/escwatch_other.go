//go:build !darwin && !linux && !freebsd && !netbsd && !openbsd

package ui

import "os"

type EscapeWatcher struct{}

func StartEscapeWatcher(_ *os.File, _ func()) *EscapeWatcher { return &EscapeWatcher{} }
func (*EscapeWatcher) Pause()                                {}
func (*EscapeWatcher) Resume()                               {}
func (*EscapeWatcher) Stop()                                 {}
