package suite

import (
	"math"
	"testing"

	"code.eitanity.com/variate"
)

// TestQueueFewBlocks: a steady-state queue's wait and stay errors come
// from its batch groups, so with fewer than 16 full blocks they are NaN,
// as the run's own errors are, where 10 blocks gave errors from 10
// groups; at the default blocks they are finite. A started run's
// repeats are independent, so 8 of them still give errors.
func TestQueueFewBlocks(t *testing.T) {
	q := queueRun(t, backlogGraph(24), variate.Config{Repeats: 8, Seed: 1})
	if math.IsNaN(q.Wait.StdErr) || math.IsNaN(q.Stay.StdErr) {
		t.Errorf("8 repeats: wait ± %v, stay ± %v", q.Wait.StdErr, q.Stay.StdErr)
	}
	for _, c := range []struct {
		block int
		ok    bool
	}{{2000, false}, {0, true}} {
		q := queueRun(t, backlogGraph(0), variate.Config{Periods: 20_000, Seed: 1, BlockPeriods: c.block})
		for _, s := range []variate.ItemStat{q.Wait, q.Stay} {
			if c.ok != !math.IsNaN(s.StdErr) || c.ok != !math.IsNaN(s.QSE[2]) {
				t.Errorf("blocks of %d: mean %v ± %v, p95 ± %v", c.block, s.Mean, s.StdErr, s.QSE[2])
			}
		}
	}
}

// TestWhenBandFewBlocks: a condition's share of periods and its parts'
// errors, over a model with delays, are NaN below 16 full blocks and
// finite at the default blocks.
func TestWhenBandFewBlocks(t *testing.T) {
	for _, c := range []struct {
		block int
		ok    bool
	}{{400, false}, {0, true}} {
		_, ws, _ := capRun(t, "settlement", func(cfg *variate.Config) {
			cfg.Periods, cfg.BlockPeriods = 4000, c.block
			cfg.When = []variate.When{{Kind: "total", From: variate.Bound{X: 200_000}}}
		})
		if c.ok != !math.IsNaN(ws.StdErr) || len(ws.Parts) == 0 || c.ok != !math.IsNaN(ws.Parts[0].MeanStdErr) {
			t.Errorf("blocks of %d: P %v ± %v, parts %+v", c.block, ws.P, ws.StdErr, ws.Parts)
		}
	}
}
