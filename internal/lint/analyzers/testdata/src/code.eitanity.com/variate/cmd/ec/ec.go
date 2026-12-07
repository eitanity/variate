package main

import "syscall/js"

type page struct {
	cb      js.Func
	pending map[int]func(js.Value) // want `a field of page carries a function value`
}

type later struct {
	then func() // want `a field of later carries a function value`
}

type step func() // want `type step carries a function value`

type host interface {
	Draw(n int) error
}

var hook func() // want `variable carries a function value`

func (p *page) register() {
	p.cb = js.FuncOf(func(js.Value, []js.Value) any {
		p.onEvent()
		return nil
	})
}

func (p *page) onEvent() {}

func (p *page) ask(then func(js.Value)) { // want `function-typed parameter or result of function ask`
	p.pending[1] = then
}

func (p *page) later() {
	f := js.FuncOf(func(js.Value, []js.Value) any { return nil }) // want `js.FuncOf outside the start-up function register or main`
	_ = f
	g := func() {} // want `function literal outside a start-up callback`
	g()
}

func main() {
	p := &page{}
	p.register()
	js.Global().Set("x", js.FuncOf(serve)) // want `js.FuncOf in a second start-up function; the callbacks are made in register`
	var h host
	_ = h
}

func serve(js.Value, []js.Value) any { return nil }
