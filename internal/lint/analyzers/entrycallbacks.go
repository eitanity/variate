package analyzers

import (
	"go/ast"
	"go/types"

	"golang.org/x/tools/go/analysis"
)

// EntryCallbacks checks own packages that run in the browser: the
// browser calls into them only through callbacks made once at start-up,
// all in one function named register or main, and nothing else carries
// code as a value. So js.FuncOf is called nowhere else, a function
// literal is written only as js.FuncOf's argument there, and no struct
// field, map value, parameter or result has a function type.
var EntryCallbacks = &analysis.Analyzer{
	Name: "entrycallbacks",
	Doc:  "browser callbacks made once, in register or main; no other function values",
	Run:  runEntryCallbacks,
}

// jsPath is the package whose FuncOf makes a browser callback.
const jsPath = "syscall/js"

func runEntryCallbacks(pass *analysis.Pass) (any, error) {
	if !inModule(pass) || !importsJS(pass.Pkg) {
		return nil, nil
	}
	var entry *ast.FuncDecl // the one function that makes the callbacks
	for _, f := range pass.Files {
		if isTest(pass, f.Pos()) {
			continue
		}
		for _, d := range f.Decls {
			switch d := d.(type) {
			case *ast.FuncDecl:
				entry = checkFunc(pass, d, entry)
			case *ast.GenDecl:
				checkTypes(pass, d)
			}
		}
	}
	return nil, nil
}

// importsJS reports whether pkg imports syscall/js.
func importsJS(pkg *types.Package) bool {
	for _, imp := range pkg.Imports() {
		if imp.Path() == jsPath {
			return true
		}
	}
	return false
}

// checkFunc checks one function, and returns the entry function: the
// one before, or d if it is the first to make callbacks.
func checkFunc(pass *analysis.Pass, d *ast.FuncDecl, entry *ast.FuncDecl) *ast.FuncDecl {
	checkSignature(pass, d.Type, "function "+d.Name.Name)
	if d.Body == nil {
		return entry
	}
	allowed := map[*ast.FuncLit]bool{} // the literals that are js.FuncOf's argument here
	ast.Inspect(d.Body, func(n ast.Node) bool {
		switch n := n.(type) {
		case *ast.CallExpr:
			if !isFuncOf(pass, n) {
				return true
			}
			switch {
			case d.Name.Name != "register" && d.Name.Name != "main":
				pass.Reportf(n.Pos(), "js.FuncOf outside the start-up function register or main")
			case entry != nil && entry != d:
				pass.Reportf(n.Pos(), "js.FuncOf in a second start-up function; the callbacks are made in %s", entry.Name.Name)
			default:
				entry = d
			}
			if len(n.Args) == 1 {
				if lit, ok := n.Args[0].(*ast.FuncLit); ok {
					allowed[lit] = true
				}
			}
		case *ast.FuncLit:
			if !allowed[n] {
				pass.Reportf(n.Pos(), "function literal outside a start-up callback")
			}
		}
		return true
	})
	return entry
}

// isFuncOf reports whether call calls syscall/js.FuncOf.
func isFuncOf(pass *analysis.Pass, call *ast.CallExpr) bool {
	sel, ok := call.Fun.(*ast.SelectorExpr)
	if !ok {
		return false
	}
	fn, ok := pass.TypesInfo.Uses[sel.Sel].(*types.Func)
	return ok && fn.Pkg() != nil && fn.Pkg().Path() == jsPath && fn.Name() == "FuncOf"
}

// checkSignature reports a parameter or result of function type.
func checkSignature(pass *analysis.Pass, ft *ast.FuncType, what string) {
	for _, list := range []*ast.FieldList{ft.Params, ft.Results} {
		if list == nil {
			continue
		}
		for _, fld := range list.List {
			if carriesFunc(fld.Type) {
				pass.Reportf(fld.Pos(), "function-typed parameter or result of %s", what)
			}
		}
	}
}

// checkTypes reports a struct field, map value or slice element of
// function type in the declared types.
func checkTypes(pass *analysis.Pass, gd *ast.GenDecl) {
	for _, sp := range gd.Specs {
		switch s := sp.(type) {
		case *ast.TypeSpec:
			st, ok := s.Type.(*ast.StructType)
			if !ok {
				if carriesFunc(s.Type) {
					pass.Reportf(s.Pos(), "type %s carries a function value", s.Name.Name)
				}
				continue
			}
			for _, fld := range st.Fields.List {
				if carriesFunc(fld.Type) {
					pass.Reportf(fld.Pos(), "a field of %s carries a function value", s.Name.Name)
				}
			}
		case *ast.ValueSpec:
			if s.Type != nil && carriesFunc(s.Type) {
				pass.Reportf(s.Pos(), "variable carries a function value")
			}
		}
	}
}

// carriesFunc reports whether a type expression is, or holds, a function
// type: directly, or as a field, map key or value, element, or pointer;
// an interface's methods are not.
func carriesFunc(e ast.Expr) bool {
	found := false
	ast.Inspect(e, func(n ast.Node) bool {
		switch n.(type) {
		case *ast.InterfaceType:
			return false // its methods are behaviour, not values carried
		case *ast.FuncType:
			found = true
		}
		return !found
	})
	return found
}
