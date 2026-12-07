package nojs

// Not a browser package: function values are left to the other checks.
var hook = func() {}

func run(f func()) { f() }

func use() { run(hook) }
