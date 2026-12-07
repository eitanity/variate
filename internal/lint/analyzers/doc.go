// Package analyzers holds the go/analysis passes behind the custom checks:
// loop bound comments, no function-typed fields, no any or type switches in
// the engine, the statement bans, a stated reason on every range over a
// map, whose order Go randomises, and, in a package that runs in the
// browser, callbacks made once at start-up and no other function values.
// Package classification is by import path under the main module.
package analyzers
