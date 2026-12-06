package suite

import (
	"math"
	"strings"
	"testing"

	"code.eitanity.com/variate"
	"code.eitanity.com/variate/config"
)

// capRun runs an example with a once-in-10 level of the total and
// returns the result, the level's figures and the block it ran in.
func capRun(t *testing.T, name string, mut func(*variate.Config)) (*variate.Result, variate.WhenStat, int64) {
	t.Helper()
	m, err := config.Load("../../examples/" + name + ".yaml")
	if err != nil {
		t.Fatal(err)
	}
	cfg := m.Config
	cfg.Workers, cfg.Seed, cfg.AllowUnconverged = 1, 12345, true
	cfg.When = []variate.When{{Kind: "total", From: variate.Bound{OneIn: 10}}}
	mut(&cfg)
	c, _, err := m.Graph.Compile(cfg)
	if err != nil {
		t.Fatal(err)
	}
	w, err := c.NewWorkspace(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	r, err := w.Run(t.Context(), cfg.Seed)
	if err != nil {
		t.Fatal(err)
	}
	var s variate.Summary
	w.Summarize(&s)
	return r, s.When[0], w.BlockPeriods()
}

// TestAdaptiveCap: an adaptive run never runs past MaxPeriods, stopping
// at it where it has not converged, its last block cut short; its blocks
// shrink so that a low cap still spreads over the batch groups, and a
// once-in-10 level of the settlement's total has an error at each cap.
func TestAdaptiveCap(t *testing.T) {
	for _, maxP := range []int64{3000, 4000, 8000, 10_000, 100_001} {
		r, ws, block := capRun(t, "settlement", func(c *variate.Config) { c.Periods, c.MaxPeriods = 0, maxP })
		if r.Periods > maxP || !r.Converged && r.Periods != maxP {
			t.Errorf("MaxPeriods %d: ran %d periods, converged %v", maxP, r.Periods, r.Converged)
		}
		if !(ws.Lower.StdErr > 0) || ws.Reason != "" {
			t.Errorf("MaxPeriods %d: level %v ± %v, reason %q", maxP, ws.Lower.X, ws.Lower.StdErr, ws.Reason)
		}
		t.Logf("MaxPeriods %d: block %d, %d periods, level %.0f ± %.0f", maxP, block, r.Periods, ws.Lower.X, ws.Lower.StdErr)
	}
	r, _, _ := capRun(t, "startup", func(c *variate.Config) { c.Repeats, c.MaxPeriods = 0, 37 })
	if r.Periods > 37 || !r.Converged && r.Periods != 37 {
		t.Errorf("started, MaxPeriods 37: ran %d repeats, converged %v", r.Periods, r.Converged)
	}
}

// TestWhenFewBlocks: a run whose periods fill fewer than minBlocks full
// blocks cannot estimate a level's error from its batch groups: 4,000
// periods in blocks of 4,096 give the level with a NaN error and a
// reason, where they panicked. The same periods in the default blocks of
// 125 answer as they did.
func TestWhenFewBlocks(t *testing.T) {
	_, ws, _ := capRun(t, "settlement", func(c *variate.Config) { c.Periods, c.BlockPeriods = 4000, 4096 })
	if !math.IsNaN(ws.Lower.StdErr) || !strings.Contains(ws.Reason, "too few full blocks") {
		t.Errorf("one block: level %v ± %v, reason %q", ws.Lower.X, ws.Lower.StdErr, ws.Reason)
	}
	_, ws, block := capRun(t, "settlement", func(c *variate.Config) { c.Periods = 4000 })
	if block != 125 || !near(ws.Lower.X, 215422.97569123324, 1e-9) || !near(ws.Lower.StdErr, 5038.484746044928, 1e-9) {
		t.Errorf("block %d: level %v ± %v, want 215422.976 ± 5038.485", block, ws.Lower.X, ws.Lower.StdErr)
	}
}

// TestAdaptiveStepCap: an adaptive run stops at its step cap with the
// task that reaches it, handing no later task its bookings, where it ran
// on to the end of its batch: the settlement at a cap of 100,000 steps
// ran 2.1 million. It passes the cap by under a task, 1.025 times it and
// 1.064 times on the bow-tie, and the same at 1 and 8 workers.
func TestAdaptiveStepCap(t *testing.T) {
	for _, ex := range []string{"settlement", "bowtie"} {
		for _, maxS := range []uint64{100_000, 1_000_000} {
			var steps [2]uint64
			for i, workers := range []int{1, 8} {
				m, err := config.Load("../../examples/" + ex + ".yaml")
				if err != nil {
					t.Fatal(err)
				}
				cfg := m.Config
				cfg.Periods, cfg.Repeats, cfg.MaxPeriods = 0, 0, 0
				cfg.Workers, cfg.Seed, cfg.AllowUnconverged, cfg.MaxSteps = workers, 1, true, maxS
				c, _, err := m.Graph.Compile(cfg)
				if err != nil {
					t.Fatal(err)
				}
				w, err := c.NewWorkspace(cfg)
				if err != nil {
					t.Fatal(err)
				}
				r, err := w.Run(t.Context(), 1)
				w.Close()
				if err != nil {
					t.Fatal(err)
				}
				steps[i] = r.Steps
				if r.Steps > maxS+maxS/10 || r.Binding == "cap" && r.Steps < maxS {
					t.Errorf("%s, %d workers, MaxSteps %d: %d steps, %s", ex, workers, maxS, r.Steps, r.Binding)
				}
				t.Logf("%s, %d workers, MaxSteps %d: %d steps (%.3fx), %d periods, %s", ex, workers, maxS, r.Steps, float64(r.Steps)/float64(maxS), r.Periods, r.Binding)
			}
			if steps[0] != steps[1] {
				t.Errorf("%s, MaxSteps %d: %d steps at 1 worker, %d at 8", ex, maxS, steps[0], steps[1])
			}
		}
	}
}
