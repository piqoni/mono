package main

import (
	"reflect"
	"testing"
)

func TestParseResumeArg(t *testing.T) {
	tests := []struct {
		name         string
		in           []string
		wantFiltered []string
		wantResume   bool
		wantTarget   string
	}{
		{
			name:         "no resume",
			in:           []string{"-p", "hi"},
			wantFiltered: []string{"-p", "hi"},
		},
		{
			name:         "bare resume",
			in:           []string{"--resume"},
			wantFiltered: []string{},
			wantResume:   true,
		},
		{
			name:         "resume followed by flag",
			in:           []string{"--resume", "-p", "continue"},
			wantFiltered: []string{"-p", "continue"},
			wantResume:   true,
		},
		{
			name:         "resume with space session id",
			in:           []string{"--resume", "20261216-221553-09bee4", "--effort", "off"},
			wantFiltered: []string{"--effort", "off"},
			wantResume:   true,
			wantTarget:   "20261216-221553-09bee4",
		},
		{
			name:         "resume with equals session id",
			in:           []string{"--resume=09bee4", "-p", "hi"},
			wantFiltered: []string{"-p", "hi"},
			wantResume:   true,
			wantTarget:   "09bee4",
		},
		{
			name:         "resume followed by multi-word prompt",
			in:           []string{"--resume", "who is ismail kadare"},
			wantFiltered: []string{"who is ismail kadare"},
			wantResume:   true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			gotF, gotR, gotT := parseResumeArg(tc.in)
			if gotR != tc.wantResume || gotT != tc.wantTarget || !reflect.DeepEqual(gotF, tc.wantFiltered) {
				t.Fatalf("parseResumeArg(%v) = (%v, %v, %q), want (%v, %v, %q)",
					tc.in, gotF, gotR, gotT, tc.wantFiltered, tc.wantResume, tc.wantTarget)
			}
		})
	}
}
