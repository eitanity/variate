package suite

import (
	"runtime"
	"testing"

	"code.eitanity.com/variate"
	"code.eitanity.com/variate/config"
)

// TestRowHeapFixed: a return period's kept rows are allocated with the
// workspace, so a cold workspace's first run allocates under 1 MB, where
// the heap's regrowth allocated 494 MB on register at its 1-in-10 total
// level over 100,000 periods, 202 MB on it capped at 40,000 periods in
// an adaptive run, and 5 MB over 100,000 repeats of a started run at
// 1-in-20.
func TestRowHeapFixed(t *testing.T) {
	m, err := config.Load("../../examples/register.yaml")
	if err != nil {
		t.Fatal(err)
	}
	level := []variate.When{{Kind: "total", From: variate.Bound{OneIn: 10}}}
	fixed := m.Config
	fixed.Workers, fixed.Seed, fixed.Periods, fixed.When = 1, 1, 100_000, level
	capped := m.Config
	capped.Workers, capped.Seed, capped.MaxPeriods, capped.AllowUnconverged, capped.When = 1, 1, 40_000, true, level
	started := splitGraph(1, 2)
	started.Start = variate.Start{Horizon: 4}
	for _, c := range []struct {
		name string
		g    variate.Graph
		cfg  variate.Config
	}{
		{"fixed", m.Graph, fixed},
		{"adaptive", m.Graph, capped},
		{"started", started, variate.Config{Repeats: 100_000, Seed: 5, Workers: 1, When: []variate.When{{Kind: "total", From: variate.Bound{OneIn: 20}}}}},
	} {
		if b, n := firstRunAlloc(t, c.g, c.cfg); b > 1<<20 {
			t.Errorf("%s: first run allocated %d bytes in %d allocations", c.name, b, n)
		}
	}
}

// firstRunAlloc is the bytes and allocations of a new workspace's first
// run.
func firstRunAlloc(t *testing.T, g variate.Graph, cfg variate.Config) (bytes, n uint64) {
	t.Helper()
	c, _, err := g.Compile(cfg)
	if err != nil {
		t.Fatal(err)
	}
	w, err := c.NewWorkspace(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	runtime.GC()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	if _, err := w.Run(t.Context(), cfg.Seed); err != nil {
		t.Fatal(err)
	}
	runtime.ReadMemStats(&after)
	return after.TotalAlloc - before.TotalAlloc, after.Mallocs - before.Mallocs
}
