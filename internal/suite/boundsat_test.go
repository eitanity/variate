package suite

import (
	"math"
	"testing"

	"code.eitanity.com/variate"
	"code.eitanity.com/variate/report"
)

// TestBoundsAtOutside: the transform's bracket read at a value outside
// the lattice reads its nearest point, and at NaN gives NaN, where a
// negative, infinite or NaN value indexed outside it and panicked; a
// layer built with a negative or NaN attachment does likewise.
func TestBoundsAtOutside(t *testing.T) {
	b := variate.Bounds{H: 0.5, Lower: []float64{0.9, 0.5, 0.2, 0.05}, Upper: []float64{1, 0.6, 0.3, 0.1}}
	y := variate.Layer{Attachment: 0.5, Limit: 1, Share: 1}
	for _, c := range []struct {
		x, lo, hi float64
	}{
		{0.7, 0.2, 0.3}, {-1, 0.9, 1}, {math.Inf(-1), 0.9, 1}, {math.Inf(1), 0.05, 0.1}, {math.NaN(), math.NaN(), math.NaN()},
	} {
		lo, hi := report.BoundsAt(b, c.x)
		if !same(lo, c.lo) || !same(hi, c.hi) {
			t.Errorf("BoundsAt(%v) = [%v, %v], want [%v, %v]", c.x, lo, hi, c.lo, c.hi)
		}
	}
	for _, c := range []struct {
		y         variate.Layer
		x, lo, hi float64
	}{
		{y, 0.2, 0.2, 0.3}, {y, -1, 0.5, 0.6}, {y, math.Inf(-1), 0.5, 0.6}, {y, 2, 0, 0}, {y, math.NaN(), math.NaN(), math.NaN()},
		{variate.Layer{}, math.Inf(1), 0.05, 0.1},
		{variate.Layer{Attachment: -5}, 0, 0.9, 1},
		{variate.Layer{Attachment: math.NaN()}, 1, math.NaN(), math.NaN()},
	} {
		lo, hi := variate.LayerBoundsAt(b, c.y, c.x)
		if !same(lo, c.lo) || !same(hi, c.hi) {
			t.Errorf("LayerBoundsAt(%+v, %v) = [%v, %v], want [%v, %v]", c.y, c.x, lo, hi, c.lo, c.hi)
		}
	}
}

func same(a, b float64) bool { return a == b || math.IsNaN(a) && math.IsNaN(b) }
