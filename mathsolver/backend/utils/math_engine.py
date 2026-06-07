"""
MathSolver Engine - Core symbolic math solving with step-by-step explanations
Supports: Arithmetic, Algebra, Calculus, Trigonometry, Statistics, Matrices, and more
"""

import sympy as sp
from sympy import (symbols, solve, diff, integrate, limit, Matrix, simplify,
    factor, expand, latex, Symbol, sqrt, log, exp, sin, cos, tan, asin, acos, atan,
    pi, E, oo, Rational, sympify, series, factorial, binomial, gcd, lcm,
    det, inv, Eq, poly, roots, groebner, nsimplify, N, Abs, floor, ceiling,
    trigsimp, radsimp, together, apart, cancel, collect, degree)
from sympy.stats import Normal, Binomial, density, E as Exp, variance
import numpy as np
import re, json, logging
from typing import Any

logger = logging.getLogger(__name__)
x, y, z, t, n = symbols('x y z t n')


MATH_TYPES = [
    "auto-detect", "arithmetic", "algebra", "linear-equations",
    "quadratic-equations", "polynomial", "simultaneous-equations",
    "functions", "graphing", "trigonometry", "geometry", "mensuration",
    "coordinate-geometry", "calculus-derivatives", "calculus-integrals",
    "limits", "statistics", "probability", "matrices", "logarithms",
    "percentages", "ratios", "number-theory", "word-problems"
]


def auto_detect(expr_str: str) -> str:
    """Detect math type from expression string."""
    s = expr_str.lower().strip()
    if any(k in s for k in ['matrix', '[[', 'det(', 'inv(']): return 'matrices'
    if any(k in s for k in ['d/dx', 'derivative', "f'(", 'diff(']): return 'calculus-derivatives'
    if any(k in s for k in ['∫', 'integral', 'integrate']): return 'calculus-integrals'
    if any(k in s for k in ['lim', 'limit', '→', '->', 'approaches']): return 'limits'
    if any(k in s for k in ['sin', 'cos', 'tan', 'sec', 'csc', 'cot']): return 'trigonometry'
    if any(k in s for k in ['log', 'ln', 'log2', 'log10']): return 'logarithms'
    if any(k in s for k in ['mean', 'median', 'mode', 'std', 'variance', 'deviation']): return 'statistics'
    if any(k in s for k in ['probability', 'p(', 'dice', 'coin', 'cards', 'permut', 'combin']): return 'probability'
    if any(k in s for k in ['%', 'percent']): return 'percentages'
    if any(k in s for k in ['ratio', ':']): return 'ratios'
    if re.search(r'[a-z]\s*[=<>]\s*[^=]', s) and ',' in s: return 'simultaneous-equations'
    if '=' in s and re.search(r'[a-wyz]', s):
        if '^2' in s or '**2' in s or 'x2' in s: return 'quadratic-equations'
        if re.search(r'\^[3-9]|\*\*[3-9]', s): return 'polynomial'
        return 'linear-equations'
    if re.search(r'[a-wyz]', s) and '=' not in s: return 'algebra'
    if any(k in s for k in ['area', 'volume', 'perimeter', 'circumference', 'radius']): return 'mensuration'
    if any(k in s for k in ['prime', 'factor', 'gcd', 'lcm', 'divisor']): return 'number-theory'
    if re.search(r'^\s*[-+]?[\d\s\+\-\*\/\(\)\^\.\%]+\s*$', s): return 'arithmetic'
    return 'algebra'


def preprocess(expr_str: str) -> str:
    """Clean and normalize expression string."""
    s = expr_str.strip()
    s = s.replace('×', '*').replace('÷', '/').replace('^', '**')
    s = s.replace('√', 'sqrt').replace('∞', 'oo')
    s = re.sub(r'(\d)([a-zA-Z])', r'\1*\2', s)  # 2x -> 2*x
    s = re.sub(r'([a-zA-Z])(\d)', r'\1**\2', s) if 'x2' in s else s
    return s


def safe_latex(expr) -> str:
    """Safe LaTeX conversion."""
    try: return latex(expr)
    except: return str(expr)


def solve_arithmetic(expr_str: str) -> dict:
    expr_str = preprocess(expr_str)
    steps = []
    try:
        # Handle percentage
        if '%' in expr_str:
            expr_str = re.sub(r'(\d+(?:\.\d+)?)\s*%', r'(\1/100)', expr_str)
        
        expr = sympify(expr_str)
        result = float(expr.evalf())
        steps.append({"step": 1, "title": "Parse Expression", "work": expr_str, "explanation": "Read the arithmetic expression."})
        steps.append({"step": 2, "title": "Evaluate", "work": f"= {safe_latex(expr)}", "explanation": "Apply order of operations (PEMDAS/BODMAS)."})
        steps.append({"step": 3, "title": "Result", "work": f"= {result}", "explanation": "Final computed value."})
        return {"answer": str(result), "latex_answer": safe_latex(N(expr, 10)), "steps": steps, "type": "arithmetic"}
    except Exception as e:
        return {"error": str(e), "steps": []}


def solve_algebra(expr_str: str) -> dict:
    expr_str = preprocess(expr_str)
    steps = []
    try:
        # If equation
        if '=' in expr_str:
            lhs, rhs = expr_str.split('=', 1)
            lhs_expr, rhs_expr = sympify(lhs), sympify(rhs)
            eq = Eq(lhs_expr, rhs_expr)
            var = list(eq.free_symbols)
            if not var: return {"error": "No variables found", "steps": []}
            var = sorted(var, key=str)[0]
            
            steps.append({"step": 1, "title": "Write Equation", "work": f"${safe_latex(eq)}$", "explanation": f"Solve for {var}."})
            
            lhs2 = lhs_expr - rhs_expr
            steps.append({"step": 2, "title": "Rearrange", "work": f"${safe_latex(lhs2)} = 0$", "explanation": "Move all terms to one side."})
            
            solution = solve(eq, var)
            simplified = [simplify(s) for s in solution]
            
            steps.append({"step": 3, "title": "Solve", "work": f"${var} = {safe_latex(simplified)}$", "explanation": f"Isolate {var} and solve."})
            
            ans = ", ".join([f"{var} = {safe_latex(s)}" for s in simplified])
            return {"answer": ans, "latex_answer": ans, "steps": steps, "solution": [str(s) for s in simplified], "type": "algebra"}
        else:
            expr = sympify(expr_str)
            factored = factor(expr)
            expanded = expand(expr)
            simplified = simplify(expr)
            
            steps.append({"step": 1, "title": "Original Expression", "work": f"${safe_latex(expr)}$", "explanation": "The input expression."})
            steps.append({"step": 2, "title": "Expand", "work": f"${safe_latex(expanded)}$", "explanation": "Expand all brackets."})
            steps.append({"step": 3, "title": "Factor", "work": f"${safe_latex(factored)}$", "explanation": "Factor the expression."})
            steps.append({"step": 4, "title": "Simplified", "work": f"${safe_latex(simplified)}$", "explanation": "Simplify to lowest terms."})
            
            return {"answer": str(simplified), "latex_answer": safe_latex(simplified), "factored": safe_latex(factored), "expanded": safe_latex(expanded), "steps": steps, "type": "algebra"}
    except Exception as e:
        return {"error": str(e), "steps": []}


def solve_quadratic(expr_str: str) -> dict:
    expr_str = preprocess(expr_str)
    steps = []
    try:
        if '=' in expr_str:
            lhs, rhs = expr_str.split('=', 1)
            expr = sympify(lhs) - sympify(rhs)
        else:
            expr = sympify(expr_str)
        
        p = poly(expr, x)
        coeffs = p.all_coeffs()
        while len(coeffs) < 3: coeffs.insert(0, 0)
        a, b, c = [float(coeffs[i]) for i in range(len(coeffs)-3, len(coeffs))]
        
        steps.append({"step": 1, "title": "Standard Form", "work": f"$ax^2 + bx + c = 0$", "explanation": "Quadratic equation standard form."})
        steps.append({"step": 2, "title": "Identify Coefficients", "work": f"$a={a},\\ b={b},\\ c={c}$", "explanation": "Extract a, b, c from the equation."})
        
        discriminant = b**2 - 4*a*c
        steps.append({"step": 3, "title": "Discriminant", "work": f"$\\Delta = b^2 - 4ac = {b}^2 - 4({a})({c}) = {discriminant}$", "explanation": f"Δ = {discriminant}. {'Two real roots' if discriminant > 0 else 'One repeated root' if discriminant == 0 else 'Complex roots'}."})
        
        solutions = solve(expr, x)
        steps.append({"step": 4, "title": "Quadratic Formula", "work": f"$x = \\frac{{-b \\pm \\sqrt{{b^2-4ac}}}}{{2a}}$", "explanation": "Apply the quadratic formula."})
        
        sol_latex = ", ".join([f"x = {safe_latex(s)}" for s in solutions])
        steps.append({"step": 5, "title": "Solutions", "work": f"${sol_latex}$", "explanation": "The roots of the equation."})
        
        vertex_x = -b / (2*a)
        vertex_y = a*vertex_x**2 + b*vertex_x + c
        steps.append({"step": 6, "title": "Vertex", "work": f"$V = ({vertex_x:.4f},\\ {vertex_y:.4f})$", "explanation": "Vertex of the parabola = (-b/2a, f(-b/2a))."})
        
        graph_data = _quadratic_graph(a, b, c)
        return {
            "answer": sol_latex, "latex_answer": sol_latex, "steps": steps,
            "discriminant": discriminant, "vertex": [vertex_x, vertex_y],
            "solutions": [str(s) for s in solutions], "graph": graph_data, "type": "quadratic-equations"
        }
    except Exception as e:
        return {"error": str(e), "steps": []}


def _quadratic_graph(a, b, c):
    vx = -b / (2*a)
    xs = np.linspace(vx - 5, vx + 5, 200).tolist()
    ys = [a*xi**2 + b*xi + c for xi in xs]
    return {"x": xs, "y": ys, "type": "line", "label": f"{a}x²+{b}x+{c}"}


def solve_linear(expr_str: str) -> dict:
    expr_str = preprocess(expr_str)
    steps = []
    try:
        if '=' not in expr_str:
            return {"error": "Linear equation must have '='", "steps": []}
        lhs, rhs = expr_str.split('=', 1)
        lhs_expr, rhs_expr = sympify(lhs), sympify(rhs)
        eq = Eq(lhs_expr, rhs_expr)
        var = sorted(eq.free_symbols, key=str)
        if not var: return {"error": "No variable found", "steps": []}
        v = var[0]
        
        steps.append({"step": 1, "title": "Equation", "work": f"${safe_latex(eq)}$", "explanation": f"Solve for {v}."})
        
        lhs2 = expand(lhs_expr - rhs_expr)
        steps.append({"step": 2, "title": "Rearrange", "work": f"${safe_latex(lhs2)} = 0$", "explanation": "Move all terms to the left side."})
        
        coef = lhs2.coeff(v)
        const = lhs2.subs(v, 0)
        steps.append({"step": 3, "title": "Collect Terms", "work": f"${safe_latex(coef)}{v} + ({safe_latex(const)}) = 0$", "explanation": "Group variable and constant terms."})
        
        sol = solve(eq, v)[0]
        steps.append({"step": 4, "title": "Isolate Variable", "work": f"${v} = {safe_latex(sol)}$", "explanation": "Divide both sides by the coefficient."})
        
        # Verify
        check = lhs_expr.subs(v, sol) - rhs_expr.subs(v, sol)
        steps.append({"step": 5, "title": "Verify", "work": f"LHS - RHS = ${safe_latex(simplify(check))}$ ✓", "explanation": "Substitute back to verify."})
        
        graph_data = {"x": list(range(-10, 11)), "y": [float(lhs_expr.subs(v, xi) - rhs_expr.subs(v, xi)) for xi in range(-10, 11)], "type": "line", "label": str(eq)}
        return {"answer": f"{v} = {safe_latex(sol)}", "latex_answer": f"{v} = {safe_latex(sol)}", "steps": steps, "graph": graph_data, "type": "linear-equations"}
    except Exception as e:
        return {"error": str(e), "steps": []}


def solve_simultaneous(expr_str: str) -> dict:
    expr_str = preprocess(expr_str)
    steps = []
    try:
        lines = [l.strip() for l in re.split(r'[,\n;]', expr_str) if l.strip()]
        eqs, all_vars = [], set()
        for line in lines:
            if '=' in line:
                lhs, rhs = line.split('=', 1)
                eq = Eq(sympify(lhs), sympify(rhs))
                eqs.append(eq)
                all_vars.update(eq.free_symbols)
        
        steps.append({"step": 1, "title": "System of Equations", "work": "\n".join([f"${safe_latex(e)}$" for e in eqs]), "explanation": "System with multiple unknowns."})
        
        var_list = sorted(all_vars, key=str)
        steps.append({"step": 2, "title": "Variables", "work": f"Unknowns: {', '.join(map(str, var_list))}", "explanation": "Identify all variables."})
        
        solution = solve(eqs, var_list)
        
        steps.append({"step": 3, "title": "Apply Elimination/Substitution", "work": "Solving system using SymPy solver", "explanation": "Eliminate variables systematically."})
        
        if isinstance(solution, dict):
            ans = ", ".join([f"{k} = {safe_latex(v)}" for k, v in solution.items()])
        elif isinstance(solution, list) and solution:
            ans = ", ".join([f"{v} = {safe_latex(s)}" for v, s in zip(var_list, solution[0] if isinstance(solution[0], (list, tuple)) else [solution[0]])])
        else:
            ans = str(solution)
        
        steps.append({"step": 4, "title": "Solution", "work": f"${ans}$", "explanation": "Values satisfying all equations."})
        
        return {"answer": ans, "latex_answer": ans, "steps": steps, "type": "simultaneous-equations"}
    except Exception as e:
        return {"error": str(e), "steps": []}


def solve_trigonometry(expr_str: str) -> dict:
    expr_str = preprocess(expr_str)
    steps = []
    try:
        # Common trig values table
        trig_table = {
            "sin(0)": "0", "sin(pi/6)": "1/2", "sin(pi/4)": "√2/2", "sin(pi/3)": "√3/2", "sin(pi/2)": "1",
            "cos(0)": "1", "cos(pi/6)": "√3/2", "cos(pi/4)": "√2/2", "cos(pi/3)": "1/2", "cos(pi/2)": "0",
        }
        
        steps.append({"step": 1, "title": "Parse Trigonometric Expression", "work": f"${expr_str}$", "explanation": "Identify trig functions and arguments."})
        
        if '=' in expr_str:
            lhs, rhs = expr_str.split('=', 1)
            eq = Eq(sympify(lhs), sympify(rhs))
            solutions = solve(eq, x)
            simplified_sols = [trigsimp(s) for s in solutions]
            
            steps.append({"step": 2, "title": "Solve Trig Equation", "work": f"${safe_latex(eq)}$", "explanation": "Find x satisfying the equation."})
            steps.append({"step": 3, "title": "Solutions", "work": f"$x = {safe_latex(simplified_sols)}$", "explanation": "Principal and general solutions."})
            
            ans = ", ".join([f"x = {safe_latex(s)}" for s in simplified_sols])
            return {"answer": ans, "latex_answer": ans, "steps": steps, "type": "trigonometry"}
        else:
            expr = sympify(expr_str)
            simplified = trigsimp(expr)
            numerical = float(simplified.evalf())
            
            steps.append({"step": 2, "title": "Apply Trig Identities", "work": f"${safe_latex(simplified)}$", "explanation": "Simplify using trig identities."})
            steps.append({"step": 3, "title": "Numerical Value", "work": f"$\\approx {numerical:.6f}$", "explanation": "Compute decimal approximation."})
            
            # Graph
            xs = np.linspace(-2*np.pi, 2*np.pi, 400).tolist()
            try:
                f = sp.lambdify(x, expr, 'numpy')
                ys = np.clip(f(np.array(xs)), -10, 10).tolist()
                graph_data = {"x": xs, "y": ys, "type": "line", "label": str(expr)}
            except:
                graph_data = None
            
            return {"answer": f"{simplified} ≈ {numerical:.6f}", "latex_answer": safe_latex(simplified), "steps": steps, "graph": graph_data, "type": "trigonometry"}
    except Exception as e:
        return {"error": str(e), "steps": []}


def solve_calculus_derivative(expr_str: str) -> dict:
    expr_str = preprocess(expr_str)
    steps = []
    try:
        # Extract expression
        m = re.search(r'd(?:/dx|iff)\s*\(?([^)]+)\)?', expr_str, re.I)
        if m:
            expr_str = m.group(1)
        
        expr = sympify(expr_str)
        steps.append({"step": 1, "title": "Identify Function", "work": f"$f(x) = {safe_latex(expr)}$", "explanation": "The function to differentiate."})
        
        # First derivative
        d1 = diff(expr, x)
        steps.append({"step": 2, "title": "Apply Differentiation Rules", "work": f"$\\frac{{df}}{{dx}} = {safe_latex(d1)}$", "explanation": "Use power rule, chain rule, product rule as applicable."})
        
        d1_simplified = simplify(d1)
        steps.append({"step": 3, "title": "Simplify", "work": f"$f'(x) = {safe_latex(d1_simplified)}$", "explanation": "Simplify the derivative."})
        
        # Second derivative
        d2 = diff(expr, x, 2)
        steps.append({"step": 4, "title": "Second Derivative", "work": f"$f''(x) = {safe_latex(simplify(d2))}$", "explanation": "Differentiate again to find f''(x)."})
        
        # Critical points
        critical = solve(d1, x)
        if critical:
            steps.append({"step": 5, "title": "Critical Points", "work": f"$x = {safe_latex(critical)}$", "explanation": "Set f'(x) = 0 and solve."})
        
        # Graph
        xs = np.linspace(-5, 5, 400).tolist()
        try:
            f_num = sp.lambdify(x, expr, 'numpy')
            fd_num = sp.lambdify(x, d1_simplified, 'numpy')
            xs_arr = np.array(xs)
            ys_f = np.clip(f_num(xs_arr), -20, 20).tolist()
            ys_d = np.clip(fd_num(xs_arr), -20, 20).tolist()
            graph_data = [
                {"x": xs, "y": ys_f, "type": "line", "label": f"f(x)={str(expr)[:30]}"},
                {"x": xs, "y": ys_d, "type": "line", "label": f"f'(x)={str(d1_simplified)[:30]}"}
            ]
        except:
            graph_data = None
        
        return {
            "answer": f"f'(x) = {safe_latex(d1_simplified)}", "latex_answer": safe_latex(d1_simplified),
            "second_derivative": safe_latex(simplify(d2)), "critical_points": [str(c) for c in critical],
            "steps": steps, "graph": graph_data, "type": "calculus-derivatives"
        }
    except Exception as e:
        return {"error": str(e), "steps": []}


def solve_calculus_integral(expr_str: str) -> dict:
    expr_str = preprocess(expr_str)
    steps = []
    try:
        # Check definite integral pattern
        m = re.search(r'integrate?\s*\((.+),\s*([\d\-]+)\s*,\s*([\d\-]+)\)', expr_str, re.I)
        definite = None
        if m:
            expr_str, a_val, b_val = m.group(1), float(m.group(2)), float(m.group(3))
            definite = (a_val, b_val)
        else:
            # Remove integral notation
            expr_str = re.sub(r'[∫integral\(\)]', '', expr_str).strip()
            expr_str = re.sub(r'dx$', '', expr_str).strip()
        
        expr = sympify(expr_str)
        steps.append({"step": 1, "title": "Identify Integrand", "work": f"$\\int {safe_latex(expr)}\\ dx$", "explanation": "The function to integrate."})
        
        indef = integrate(expr, x)
        steps.append({"step": 2, "title": "Apply Integration Rules", "work": f"$\\int {safe_latex(expr)}\\ dx = {safe_latex(indef)} + C$", "explanation": "Use power rule, substitution, or integration by parts."})
        
        simplified_indef = simplify(indef)
        steps.append({"step": 3, "title": "Indefinite Integral", "work": f"$= {safe_latex(simplified_indef)} + C$", "explanation": "C is the constant of integration."})
        
        if definite:
            a_s, b_s = definite
            def_result = simplified_indef.subs(x, b_s) - simplified_indef.subs(x, a_s)
            def_val = float(def_result.evalf())
            steps.append({"step": 4, "title": "Definite Integral", "work": f"$\\int_{{{a_s}}}^{{{b_s}}} {safe_latex(expr)}\\ dx = [{safe_latex(simplified_indef)}]_{{{a_s}}}^{{{b_s}}} = {def_val:.6f}$", "explanation": "Apply the Fundamental Theorem of Calculus."})
            ans = f"∫ from {a_s} to {b_s} = {def_val:.6f}"
        else:
            ans = f"∫ = {safe_latex(simplified_indef)} + C"
        
        # Graph
        xs = np.linspace(-5, 5, 400).tolist()
        try:
            f_num = sp.lambdify(x, expr, 'numpy')
            fi_num = sp.lambdify(x, simplified_indef, 'numpy')
            xs_arr = np.array(xs)
            ys_f = np.clip(f_num(xs_arr), -20, 20).tolist()
            ys_i = np.clip(fi_num(xs_arr), -20, 20).tolist()
            graph_data = [
                {"x": xs, "y": ys_f, "type": "line", "label": f"f(x)"},
                {"x": xs, "y": ys_i, "type": "line", "label": f"F(x)"}
            ]
        except:
            graph_data = None
        
        return {"answer": ans, "latex_answer": safe_latex(simplified_indef) + " + C", "indefinite": safe_latex(simplified_indef), "steps": steps, "graph": graph_data, "type": "calculus-integrals"}
    except Exception as e:
        return {"error": str(e), "steps": []}


def solve_limits(expr_str: str) -> dict:
    expr_str = preprocess(expr_str)
    steps = []
    try:
        # Parse: lim(expr, x, value) or lim x->0 expr
        m = re.search(r'lim(?:it)?\s*\((.+),\s*([a-z])\s*,\s*([^)]+)\)', expr_str, re.I)
        if m:
            func_str, var_str, val_str = m.group(1), m.group(2), m.group(3)
        else:
            m2 = re.search(r'lim.*?([a-z])\s*[-→>]+\s*([^\s]+)\s+(.+)', expr_str, re.I)
            if m2:
                var_str, val_str, func_str = m2.group(1), m2.group(2), m2.group(3)
            else:
                parts = expr_str.replace('lim', '').split()
                func_str = expr_str
                var_str, val_str = 'x', '0'
        
        val_str = val_str.replace('inf', 'oo').replace('∞', 'oo')
        var = symbols(var_str)
        val = sympify(val_str)
        func = sympify(func_str)
        
        steps.append({"step": 1, "title": "Limit Expression", "work": f"$\\lim_{{{var_str} \\to {safe_latex(val)}}} {safe_latex(func)}$", "explanation": "Evaluate the limit."})
        
        # Direct substitution attempt
        try:
            direct = func.subs(var, val)
            direct_val = float(direct.evalf())
            if not (np.isnan(direct_val) or np.isinf(direct_val)):
                steps.append({"step": 2, "title": "Direct Substitution", "work": f"$= {safe_latex(direct)} = {direct_val}$", "explanation": "Substitute value directly."})
                return {"answer": str(direct_val), "latex_answer": safe_latex(direct), "steps": steps, "type": "limits"}
        except:
            pass
        
        # L'Hôpital or algebraic
        steps.append({"step": 2, "title": "Indeterminate Form", "work": f"Direct substitution gives indeterminate form", "explanation": "Apply L'Hôpital's rule or algebraic manipulation."})
        
        lim_result = limit(func, var, val)
        lim_simplified = simplify(lim_result)
        steps.append({"step": 3, "title": "Apply Limit Laws", "work": f"$\\lim = {safe_latex(lim_simplified)}$", "explanation": "Use L'Hôpital's rule if 0/0 or ∞/∞ form."})
        
        try:
            numerical = float(lim_simplified.evalf())
            ans = str(numerical)
        except:
            ans = str(lim_simplified)
        
        return {"answer": ans, "latex_answer": safe_latex(lim_simplified), "steps": steps, "type": "limits"}
    except Exception as e:
        return {"error": str(e), "steps": []}


def solve_matrix(expr_str: str) -> dict:
    steps = []
    try:
        # Parse matrix: [[1,2],[3,4]]
        nums = re.findall(r'\[([^\[\]]+)\]', expr_str)
        if not nums:
            return {"error": "Invalid matrix format. Use [[a,b],[c,d]]", "steps": []}
        
        rows = [[float(x.strip()) for x in row.split(',')] for row in nums]
        M = Matrix(rows)
        
        steps.append({"step": 1, "title": "Input Matrix", "work": f"$A = {safe_latex(M)}$", "explanation": f"{M.rows}×{M.cols} matrix."})
        
        result = {
            "matrix": [[float(M[i,j]) for j in range(M.cols)] for i in range(M.rows)],
            "shape": [M.rows, M.cols], "steps": steps, "type": "matrices"
        }
        
        # Operation detection
        op = expr_str.lower()
        
        if M.rows == M.cols:
            d = M.det()
            steps.append({"step": 2, "title": "Determinant", "work": f"$\\det(A) = {safe_latex(d)}$", "explanation": "det(A) using cofactor expansion."})
            result["determinant"] = float(d)
            
            tr = M.trace()
            steps.append({"step": 3, "title": "Trace", "work": f"$\\text{{tr}}(A) = {safe_latex(tr)}$", "explanation": "Sum of diagonal elements."})
            result["trace"] = float(tr)
            
            try:
                inv_M = M.inv()
                steps.append({"step": 4, "title": "Inverse", "work": f"$A^{{-1}} = {safe_latex(inv_M)}$", "explanation": "Inverse matrix such that A·A⁻¹ = I."})
                result["inverse"] = [[float(inv_M[i,j]) for j in range(inv_M.cols)] for i in range(inv_M.rows)]
            except:
                steps.append({"step": 4, "title": "Inverse", "work": "Matrix is singular (not invertible)", "explanation": "det(A) = 0 means no inverse exists."})
            
            evals = M.eigenvals()
            evects = M.eigenvects()
            steps.append({"step": 5, "title": "Eigenvalues", "work": f"$\\lambda = {safe_latex(list(evals.keys()))}$", "explanation": "λ where det(A-λI) = 0."})
            result["eigenvalues"] = [str(k) for k in evals.keys()]
        
        T = M.T
        steps.append({"step": len(steps)+1, "title": "Transpose", "work": f"$A^T = {safe_latex(T)}$", "explanation": "Swap rows and columns."})
        result["transpose"] = [[float(T[i,j]) for j in range(T.cols)] for i in range(T.rows)]
        
        rank = M.rank()
        steps.append({"step": len(steps)+1, "title": "Rank", "work": f"$\\text{{rank}}(A) = {rank}$", "explanation": "Number of linearly independent rows/columns."})
        result["rank"] = rank
        
        result["answer"] = f"{M.rows}×{M.cols} matrix | det={result.get('determinant','N/A')} | rank={rank}"
        result["latex_answer"] = safe_latex(M)
        return result
    except Exception as e:
        return {"error": str(e), "steps": []}


def solve_statistics(expr_str: str) -> dict:
    steps = []
    try:
        # Extract numbers
        nums_str = re.findall(r'-?\d+(?:\.\d+)?', expr_str)
        if not nums_str:
            return {"error": "Provide a list of numbers.", "steps": []}
        
        data = [float(n) for n in nums_str]
        arr = np.array(data)
        n_val = len(data)
        
        steps.append({"step": 1, "title": "Dataset", "work": f"Data = {data}", "explanation": f"n = {n_val} values."})
        
        mean = float(np.mean(arr))
        steps.append({"step": 2, "title": "Mean", "work": f"$\\bar{{x}} = \\frac{{\\sum x_i}}{{n}} = \\frac{{{sum(data)}}}{{{n_val}}} = {mean:.4f}$", "explanation": "Sum of all values divided by count."})
        
        sorted_data = sorted(data)
        if n_val % 2 == 0:
            median = (sorted_data[n_val//2-1] + sorted_data[n_val//2]) / 2
        else:
            median = sorted_data[n_val//2]
        steps.append({"step": 3, "title": "Median", "work": f"Sorted: {sorted_data}\nMedian = {median}", "explanation": "Middle value of sorted data."})
        
        from collections import Counter
        counts = Counter(data)
        mode_val = counts.most_common(1)[0][0]
        steps.append({"step": 4, "title": "Mode", "work": f"Mode = {mode_val}", "explanation": "Most frequently occurring value."})
        
        variance = float(np.var(arr, ddof=1))
        std_dev = float(np.std(arr, ddof=1))
        steps.append({"step": 5, "title": "Variance & Std Dev", "work": f"$s^2 = {variance:.4f},\\ s = {std_dev:.4f}$", "explanation": "Measure of data spread."})
        
        steps.append({"step": 6, "title": "Range & IQR", "work": f"Range = {max(data)-min(data):.4f}, IQR = {float(np.percentile(arr,75)-np.percentile(arr,25)):.4f}", "explanation": "Spread statistics."})
        
        return {
            "answer": f"Mean={mean:.4f}, Median={median}, Mode={mode_val}, StdDev={std_dev:.4f}",
            "latex_answer": f"\\bar{{x}} = {mean:.4f}",
            "mean": mean, "median": median, "mode": mode_val,
            "variance": variance, "std_dev": std_dev,
            "min": float(arr.min()), "max": float(arr.max()),
            "q1": float(np.percentile(arr,25)), "q3": float(np.percentile(arr,75)),
            "data": data, "steps": steps,
            "graph": {"x": list(range(len(data))), "y": data, "type": "bar", "label": "Data Distribution"},
            "type": "statistics"
        }
    except Exception as e:
        return {"error": str(e), "steps": []}


def solve_probability(expr_str: str) -> dict:
    steps = []
    try:
        s = expr_str.lower()
        
        # Permutation: nPr
        m = re.search(r'(\d+)\s*p\s*(\d+)', s)
        if m:
            n_v, r_v = int(m.group(1)), int(m.group(2))
            result = int(factorial(n_v) / factorial(n_v - r_v))
            steps.append({"step": 1, "title": "Permutation Formula", "work": f"$P(n,r) = \\frac{{n!}}{{(n-r)!}}$", "explanation": "Ordered selection without replacement."})
            steps.append({"step": 2, "title": "Substitute", "work": f"$P({n_v},{r_v}) = \\frac{{{n_v}!}}{{{n_v-r_v}!}} = {result}$", "explanation": f"Number of ways to choose {r_v} items from {n_v} in order."})
            return {"answer": str(result), "latex_answer": f"P({n_v},{r_v}) = {result}", "steps": steps, "type": "probability"}
        
        # Combination: nCr
        m = re.search(r'(\d+)\s*c\s*(\d+)', s)
        if m:
            n_v, r_v = int(m.group(1)), int(m.group(2))
            result = int(binomial(n_v, r_v))
            steps.append({"step": 1, "title": "Combination Formula", "work": f"$C(n,r) = \\binom{{n}}{{r}} = \\frac{{n!}}{{r!(n-r)!}}$", "explanation": "Unordered selection without replacement."})
            steps.append({"step": 2, "title": "Substitute", "work": f"$C({n_v},{r_v}) = \\frac{{{n_v}!}}{{{r_v}!\\cdot{n_v-r_v}!}} = {result}$", "explanation": f"Choose {r_v} from {n_v}."})
            return {"answer": str(result), "latex_answer": f"\\binom{{{n_v}}}{{{r_v}}} = {result}", "steps": steps, "type": "probability"}
        
        # Simple probability fraction
        m = re.search(r'(\d+)\s*/\s*(\d+)', s)
        if m:
            num, den = int(m.group(1)), int(m.group(2))
            prob = num / den
            percent = prob * 100
            steps.append({"step": 1, "title": "Probability", "work": f"$P = \\frac{{{num}}}{{{den}}} = {prob:.6f}$", "explanation": "Favorable outcomes / Total outcomes."})
            steps.append({"step": 2, "title": "Percentage", "work": f"$P = {percent:.2f}\\%$", "explanation": "Convert to percentage."})
            steps.append({"step": 3, "title": "Complement", "work": f"$P(\\text{{not}}) = 1 - {prob:.6f} = {1-prob:.6f}$", "explanation": "P(complement) = 1 - P(event)."})
            return {"answer": f"{prob:.6f} ({percent:.2f}%)", "latex_answer": f"P = \\frac{{{num}}}{{{den}}} = {prob:.4f}", "steps": steps, "type": "probability"}
        
        return {"error": "Provide probability as fraction (e.g., 3/6) or permutation/combination (nPr/nCr).", "steps": []}
    except Exception as e:
        return {"error": str(e), "steps": []}


def solve_logarithm(expr_str: str) -> dict:
    expr_str = preprocess(expr_str)
    steps = []
    try:
        if '=' in expr_str:
            lhs, rhs = expr_str.split('=', 1)
            eq = Eq(sympify(lhs), sympify(rhs))
            var = sorted(eq.free_symbols, key=str)
            if var:
                sol = solve(eq, var[0])
                steps.append({"step": 1, "title": "Log Equation", "work": f"${safe_latex(eq)}$", "explanation": "Equation with logarithm."})
                steps.append({"step": 2, "title": "Properties Used", "work": "$\\log_b(x) = y \\Leftrightarrow b^y = x$", "explanation": "Convert between log and exponential form."})
                sol_simplified = [simplify(s) for s in sol]
                steps.append({"step": 3, "title": "Solution", "work": f"${var[0]} = {safe_latex(sol_simplified)}$", "explanation": "Solved for the variable."})
                ans = f"{var[0]} = {safe_latex(sol_simplified)}"
                return {"answer": ans, "latex_answer": ans, "steps": steps, "type": "logarithms"}
        
        expr = sympify(expr_str)
        result = simplify(expr)
        numerical = float(result.evalf())
        
        steps.append({"step": 1, "title": "Expression", "work": f"${safe_latex(expr)}$", "explanation": "Logarithmic expression."})
        steps.append({"step": 2, "title": "Simplify", "work": f"$= {safe_latex(result)}$", "explanation": "Apply log properties: log(ab)=log(a)+log(b), etc."})
        steps.append({"step": 3, "title": "Numerical Value", "work": f"$\\approx {numerical:.6f}$", "explanation": "Decimal approximation."})
        
        return {"answer": str(numerical), "latex_answer": safe_latex(result), "steps": steps, "type": "logarithms"}
    except Exception as e:
        return {"error": str(e), "steps": []}


def solve_geometry(expr_str: str) -> dict:
    steps = []
    s = expr_str.lower()
    try:
        nums = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', expr_str)]
        
        formulas = {
            "circle": {"area": "π×r²", "circumference": "2πr"},
            "rectangle": {"area": "l×w", "perimeter": "2(l+w)"},
            "triangle": {"area": "½×b×h"},
            "sphere": {"volume": "⁴⁄₃πr³", "surface_area": "4πr²"},
            "cylinder": {"volume": "πr²h", "surface_area": "2πr(r+h)"},
            "cube": {"volume": "s³", "surface_area": "6s²"},
        }
        
        results = {}
        
        if 'circle' in s and nums:
            r = nums[0]
            area = np.pi * r**2
            circumference = 2 * np.pi * r
            steps.append({"step": 1, "title": "Circle", "work": f"$r = {r}$", "explanation": "Given radius."})
            steps.append({"step": 2, "title": "Area", "work": f"$A = \\pi r^2 = \\pi \\times {r}^2 = {area:.4f}$", "explanation": "Area formula."})
            steps.append({"step": 3, "title": "Circumference", "work": f"$C = 2\\pi r = 2\\pi \\times {r} = {circumference:.4f}$", "explanation": "Circumference formula."})
            results = {"area": area, "circumference": circumference}
            ans = f"Area = {area:.4f}, Circumference = {circumference:.4f}"
        
        elif 'rectangle' in s and len(nums) >= 2:
            l, w = nums[0], nums[1]
            area = l * w
            perimeter = 2 * (l + w)
            steps.append({"step": 1, "title": "Rectangle", "work": f"$l = {l},\\ w = {w}$", "explanation": "Given dimensions."})
            steps.append({"step": 2, "title": "Area", "work": f"$A = l \\times w = {l} \\times {w} = {area}$", "explanation": "Area formula."})
            steps.append({"step": 3, "title": "Perimeter", "work": f"$P = 2(l+w) = 2({l}+{w}) = {perimeter}$", "explanation": "Perimeter formula."})
            results = {"area": area, "perimeter": perimeter}
            ans = f"Area = {area}, Perimeter = {perimeter}"
        
        elif 'triangle' in s and len(nums) >= 2:
            if len(nums) >= 3:
                # Heron's formula
                a, b, c = nums[0], nums[1], nums[2]
                s_val = (a+b+c)/2
                area = np.sqrt(s_val*(s_val-a)*(s_val-b)*(s_val-c))
                steps.append({"step": 1, "title": "Triangle (Heron's)", "work": f"$a={a}, b={b}, c={c}$", "explanation": "Three sides given."})
                steps.append({"step": 2, "title": "Semi-perimeter", "work": f"$s = \\frac{{a+b+c}}{{2}} = {s_val}$", "explanation": "Semi-perimeter."})
                steps.append({"step": 3, "title": "Heron's Formula", "work": f"$A = \\sqrt{{s(s-a)(s-b)(s-c)}} = {area:.4f}$", "explanation": "Area from three sides."})
                ans = f"Area = {area:.4f}, Perimeter = {a+b+c}"
            else:
                b, h = nums[0], nums[1]
                area = 0.5 * b * h
                steps.append({"step": 1, "title": "Triangle", "work": f"$b = {b},\\ h = {h}$", "explanation": "Base and height."})
                steps.append({"step": 2, "title": "Area", "work": f"$A = \\frac{{1}}{{2}}bh = \\frac{{1}}{{2}} \\times {b} \\times {h} = {area}$", "explanation": "Area formula."})
                ans = f"Area = {area}"
        
        elif 'sphere' in s and nums:
            r = nums[0]
            volume = (4/3) * np.pi * r**3
            surface = 4 * np.pi * r**2
            steps.append({"step": 1, "title": "Sphere", "work": f"$r = {r}$", "explanation": "Given radius."})
            steps.append({"step": 2, "title": "Volume", "work": f"$V = \\frac{{4}}{{3}}\\pi r^3 = {volume:.4f}$", "explanation": "Volume formula."})
            steps.append({"step": 3, "title": "Surface Area", "work": f"$SA = 4\\pi r^2 = {surface:.4f}$", "explanation": "Surface area formula."})
            ans = f"Volume = {volume:.4f}, Surface Area = {surface:.4f}"
        
        elif 'cylinder' in s and len(nums) >= 2:
            r, h = nums[0], nums[1]
            volume = np.pi * r**2 * h
            surface = 2 * np.pi * r * (r + h)
            steps.append({"step": 1, "title": "Cylinder", "work": f"$r={r},\\ h={h}$", "explanation": "Given radius and height."})
            steps.append({"step": 2, "title": "Volume", "work": f"$V = \\pi r^2 h = {volume:.4f}$", "explanation": "Volume formula."})
            steps.append({"step": 3, "title": "Surface Area", "work": f"$SA = 2\\pi r(r+h) = {surface:.4f}$", "explanation": "Surface area formula."})
            ans = f"Volume = {volume:.4f}, Surface Area = {surface:.4f}"
        
        else:
            return {"error": "Specify shape (circle, rectangle, triangle, sphere, cylinder) with dimensions.", "steps": []}
        
        return {"answer": ans, "latex_answer": ans, "steps": steps, "type": "geometry", **results}
    except Exception as e:
        return {"error": str(e), "steps": []}


def solve_percentage(expr_str: str) -> dict:
    steps = []
    try:
        s = expr_str.lower()
        nums = [float(x) for x in re.findall(r'\d+(?:\.\d+)?', expr_str)]
        
        if 'of' in s and len(nums) >= 2:
            pct, total = nums[0], nums[1]
            result = (pct / 100) * total
            steps.append({"step": 1, "title": "Percentage of Number", "work": f"${pct}\\% \\text{{ of }} {total}$", "explanation": "Find what percentage of a number is."})
            steps.append({"step": 2, "title": "Formula", "work": f"$= \\frac{{{pct}}}{{100}} \\times {total} = {result}$", "explanation": "Divide percent by 100, multiply by number."})
            return {"answer": str(result), "latex_answer": f"{result}", "steps": steps, "type": "percentages"}
        
        if 'increase' in s and len(nums) >= 2:
            orig, new = nums[0], nums[1]
            pct_change = ((new - orig) / orig) * 100
            steps.append({"step": 1, "title": "Percentage Change", "work": f"$\\frac{{\\text{{New}}-\\text{{Original}}}}{{\\text{{Original}}}} \\times 100$", "explanation": "Percentage increase formula."})
            steps.append({"step": 2, "title": "Calculate", "work": f"$= \\frac{{{new}-{orig}}}{{{orig}}} \\times 100 = {pct_change:.2f}\\%$", "explanation": "Substitute and compute."})
            return {"answer": f"{pct_change:.2f}%", "latex_answer": f"{pct_change:.2f}\\%", "steps": steps, "type": "percentages"}
        
        if len(nums) >= 2:
            part, whole = nums[0], nums[1]
            pct = (part / whole) * 100
            steps.append({"step": 1, "title": "What Percent?", "work": f"$\\frac{{{part}}}{{{whole}}} \\times 100$", "explanation": "Part divided by whole, times 100."})
            steps.append({"step": 2, "title": "Result", "work": f"$= {pct:.2f}\\%$", "explanation": "Percentage value."})
            return {"answer": f"{pct:.2f}%", "latex_answer": f"{pct:.2f}\\%", "steps": steps, "type": "percentages"}
        
        return {"error": "Provide numbers. Examples: '25% of 200', '30 is what percent of 120'", "steps": []}
    except Exception as e:
        return {"error": str(e), "steps": []}


def solve_number_theory(expr_str: str) -> dict:
    steps = []
    s = expr_str.lower()
    try:
        nums = [int(float(x)) for x in re.findall(r'\d+', expr_str)]
        
        if 'prime' in s and nums:
            n_val = nums[0]
            from sympy import isprime, primerange
            is_p = isprime(n_val)
            steps.append({"step": 1, "title": "Prime Check", "work": f"Is {n_val} prime?", "explanation": "A prime has exactly 2 divisors: 1 and itself."})
            if not is_p:
                from sympy import factorint
                factors = factorint(n_val)
                steps.append({"step": 2, "title": "Prime Factorization", "work": f"${n_val} = {' \\times '.join([f'{p}^{{{e}}}' if e>1 else str(p) for p,e in factors.items()])}$", "explanation": "Express as product of primes."})
            ans = f"{n_val} is {'prime' if is_p else 'not prime'}"
            return {"answer": ans, "latex_answer": ans, "steps": steps, "type": "number-theory"}
        
        if 'gcd' in s and len(nums) >= 2:
            g = int(gcd(nums[0], nums[1]))
            steps.append({"step": 1, "title": "GCD (Euclidean Algorithm)", "work": f"gcd({nums[0]}, {nums[1]})", "explanation": "Greatest Common Divisor."})
            a, b = nums[0], nums[1]
            while b:
                steps.append({"step": len(steps)+1, "title": f"Step", "work": f"{a} = {b} × {a//b} + {a%b}", "explanation": "Apply division algorithm."})
                a, b = b, a % b
            steps.append({"step": len(steps)+1, "title": "Result", "work": f"GCD = {g}", "explanation": "Last non-zero remainder."})
            return {"answer": str(g), "latex_answer": f"\\gcd = {g}", "steps": steps, "type": "number-theory"}
        
        if 'lcm' in s and len(nums) >= 2:
            l = int(lcm(nums[0], nums[1]))
            g = int(gcd(nums[0], nums[1]))
            steps.append({"step": 1, "title": "LCM Formula", "work": f"$\\text{{LCM}}(a,b) = \\frac{{a \\times b}}{{\\gcd(a,b)}}$", "explanation": "LCM using GCD."})
            steps.append({"step": 2, "title": "Calculate", "work": f"$= \\frac{{{nums[0]} \\times {nums[1]}}}{{{g}}} = {l}$", "explanation": "Substitute values."})
            return {"answer": str(l), "latex_answer": f"\\text{{LCM}} = {l}", "steps": steps, "type": "number-theory"}
        
        if 'factor' in s and nums:
            from sympy import factorint
            n_val = nums[0]
            factors = factorint(n_val)
            factor_str = ' × '.join([f"{p}^{e}" if e>1 else str(p) for p,e in factors.items()])
            steps.append({"step": 1, "title": "Factorize", "work": f"${n_val} = {factor_str}$", "explanation": "Express as product of prime factors."})
            return {"answer": factor_str, "latex_answer": factor_str, "steps": steps, "type": "number-theory"}
        
        return {"error": "Specify operation: 'is 17 prime?', 'gcd(12,18)', 'lcm(4,6)', 'factor 120'", "steps": []}
    except Exception as e:
        return {"error": str(e), "steps": []}


def solve_function(expr_str: str) -> dict:
    expr_str = preprocess(expr_str)
    steps = []
    try:
        # Extract function expression
        m = re.match(r'f\s*\(\s*x\s*\)\s*=\s*(.+)', expr_str, re.I)
        func_expr = sympify(m.group(1) if m else expr_str)
        
        steps.append({"step": 1, "title": "Function", "work": f"$f(x) = {safe_latex(func_expr)}$", "explanation": "Define the function."})
        
        # Domain analysis
        domain_issues = []
        if func_expr.has(sqrt):
            steps.append({"step": 2, "title": "Domain", "work": "All x where expression under √ ≥ 0", "explanation": "Square root requires non-negative argument."})
        elif func_expr.has(log):
            steps.append({"step": 2, "title": "Domain", "work": "All x where log argument > 0", "explanation": "Logarithm requires positive argument."})
        else:
            steps.append({"step": 2, "title": "Domain", "work": "All real numbers ℝ", "explanation": "No restrictions for polynomial/trig functions."})
        
        # Key features
        d1 = diff(func_expr, x)
        critical = solve(d1, x)
        if critical:
            steps.append({"step": 3, "title": "Critical Points", "work": f"$f'(x) = {safe_latex(simplify(d1))} = 0$\n$x = {safe_latex(critical)}$", "explanation": "Points where f'(x) = 0 (maxima/minima)."})
        
        # y-intercept
        y_int = func_expr.subs(x, 0)
        steps.append({"step": 4, "title": "Y-Intercept", "work": f"$f(0) = {safe_latex(y_int)} = {float(y_int.evalf()):.4f}$", "explanation": "Substitute x = 0."})
        
        # x-intercepts
        x_ints = solve(func_expr, x)
        if x_ints:
            steps.append({"step": 5, "title": "X-Intercepts", "work": f"$x = {safe_latex(x_ints)}$", "explanation": "Roots: solve f(x) = 0."})
        
        # Graph
        xs = np.linspace(-10, 10, 500).tolist()
        try:
            f_num = sp.lambdify(x, func_expr, 'numpy')
            ys = np.clip(f_num(np.array(xs)), -50, 50).tolist()
            graph_data = {"x": xs, "y": ys, "type": "line", "label": f"f(x) = {str(func_expr)[:40]}"}
        except:
            graph_data = None
        
        return {
            "answer": f"f(x) = {safe_latex(func_expr)}", "latex_answer": safe_latex(func_expr),
            "steps": steps, "graph": graph_data,
            "critical_points": [str(c) for c in critical],
            "y_intercept": float(y_int.evalf()),
            "x_intercepts": [str(r) for r in x_ints], "type": "functions"
        }
    except Exception as e:
        return {"error": str(e), "steps": []}


def solve_polynomial(expr_str: str) -> dict:
    expr_str = preprocess(expr_str)
    steps = []
    try:
        if '=' in expr_str:
            lhs, rhs = expr_str.split('=', 1)
            expr = sympify(lhs) - sympify(rhs)
        else:
            expr = sympify(expr_str)
        
        steps.append({"step": 1, "title": "Polynomial", "work": f"${safe_latex(expr)} = 0$", "explanation": "Find roots of the polynomial."})
        
        factored = factor(expr)
        steps.append({"step": 2, "title": "Factor", "work": f"${safe_latex(factored)}$", "explanation": "Factor the polynomial completely."})
        
        all_roots = roots(expr, x)
        real_roots = [r for r in all_roots if sp.im(r) == 0]
        
        steps.append({"step": 3, "title": "Roots", "work": f"$x = {safe_latex(list(all_roots.keys()))}$", "explanation": "Solve factored form for zeros."})
        
        degree_n = degree(expr, x)
        steps.append({"step": 4, "title": "Degree & Leading Coefficient", "work": f"Degree: {degree_n}, Factored: ${safe_latex(factored)}$", "explanation": "Highest power determines degree."})
        
        # Graph
        xs = np.linspace(-5, 5, 400).tolist()
        try:
            f_num = sp.lambdify(x, expr, 'numpy')
            ys = np.clip(f_num(np.array(xs)), -100, 100).tolist()
            graph_data = {"x": xs, "y": ys, "type": "line", "label": str(expr)[:40]}
        except:
            graph_data = None
        
        return {
            "answer": f"Roots: {[str(r) for r in all_roots.keys()]}", "latex_answer": safe_latex(factored),
            "factored": safe_latex(factored), "roots": [str(r) for r in all_roots.keys()],
            "degree": degree_n, "steps": steps, "graph": graph_data, "type": "polynomial"
        }
    except Exception as e:
        return {"error": str(e), "steps": []}


def solve_ratio(expr_str: str) -> dict:
    steps = []
    try:
        parts = re.findall(r'\d+(?:\.\d+)?', expr_str)
        if len(parts) < 2:
            return {"error": "Provide a ratio like 3:4 or 3:4:5", "steps": []}
        
        nums = [float(p) for p in parts]
        total = sum(nums)
        
        steps.append({"step": 1, "title": "Given Ratio", "work": ":".join(parts), "explanation": "The given ratio."})
        
        simplified = [n/min(nums) for n in nums]
        steps.append({"step": 2, "title": "Simplify", "work": ":".join([f"{s:.2f}" for s in simplified]), "explanation": "Divide by smallest value."})
        
        percentages = [(n/total)*100 for n in nums]
        pct_str = " | ".join([f"Part {i+1}: {p:.2f}%" for i,p in enumerate(percentages)])
        steps.append({"step": 3, "title": "As Percentages", "work": pct_str, "explanation": "Each part as % of total."})
        
        # If total amount given
        amount_match = re.search(r'total\s*(?:of\s*)?(\d+)', expr_str.lower())
        if amount_match:
            total_amt = float(amount_match.group(1))
            shares = [(n/total)*total_amt for n in nums]
            steps.append({"step": 4, "title": "Distribution", "work": " | ".join([f"Part {i+1}: {s:.2f}" for i,s in enumerate(shares)]), "explanation": f"Distribute {total_amt} in ratio {':'.join(parts)}."})
        
        return {"answer": f"Simplified ratio: {':'.join([str(int(s)) if s==int(s) else f'{s:.2f}' for s in simplified])}", "latex_answer": ":".join(parts), "steps": steps, "type": "ratios"}
    except Exception as e:
        return {"error": str(e), "steps": []}


# Main dispatch function
def solve(problem: str, math_type: str = "auto-detect") -> dict:
    """Main solver dispatcher."""
    if not problem or not problem.strip():
        return {"error": "Please enter a math problem.", "steps": []}
    
    if math_type == "auto-detect" or not math_type:
        math_type = auto_detect(problem)
    
    logger.info(f"Solving [{math_type}]: {problem[:80]}")
    
    solvers = {
        "arithmetic": solve_arithmetic,
        "algebra": solve_algebra,
        "linear-equations": solve_linear,
        "quadratic-equations": solve_quadratic,
        "polynomial": solve_polynomial,
        "simultaneous-equations": solve_simultaneous,
        "functions": solve_function,
        "graphing": solve_function,
        "trigonometry": solve_trigonometry,
        "geometry": solve_geometry,
        "mensuration": solve_geometry,
        "coordinate-geometry": solve_algebra,
        "calculus-derivatives": solve_calculus_derivative,
        "calculus-integrals": solve_calculus_integral,
        "limits": solve_limits,
        "statistics": solve_statistics,
        "probability": solve_probability,
        "matrices": solve_matrix,
        "logarithms": solve_logarithm,
        "percentages": solve_percentage,
        "ratios": solve_ratio,
        "number-theory": solve_number_theory,
        "word-problems": solve_arithmetic,
    }
    
    solver_fn = solvers.get(math_type, solve_algebra)
    result = solver_fn(problem)
    result["detected_type"] = math_type
    return result
