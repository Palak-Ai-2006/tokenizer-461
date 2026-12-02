#!/usr/bin/env python3
"""
Builder and verifier for the Mini461 tokenizer benchmark corpus.

Generates:
  - train.json (~180 lines of Mini461 code)
  - test.json  (~64 lines of Mini461 code with ground-truth tokens and [start, end] spans)

Every sample is automatically aligned so that `code[start:end] == token` for all
tokens, with zero manual index counting. Also runs leakage and OOV checks.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple


def compute_and_verify_spans(code: str, tokens: List[str]) -> List[List[int]]:
    """
    Locate each expected token left-to-right in `code`, skipping only whitespace,
    and verify that the resulting [start, end] spans reconstruct all non-whitespace
    characters of `code` in exact order.
    """
    spans: List[List[int]] = []
    cursor = 0
    n = len(code)

    for tok in tokens:
        if not tok:
            raise ValueError(f"Empty token in token list for code: {code!r}")

        while cursor < n and code[cursor].isspace():
            cursor += 1

        if not code.startswith(tok, cursor):
            found = code[cursor : cursor + len(tok) + 10]
            raise ValueError(
                f"Token alignment mismatch in {code!r} at index {cursor}: "
                f"expected {tok!r}, found {found!r}"
            )

        start = cursor
        end = cursor + len(tok)
        assert code[start:end] == tok
        spans.append([start, end])
        cursor = end

    while cursor < n and code[cursor].isspace():
        cursor += 1

    if cursor != n:
        raise ValueError(
            f"Unconsumed trailing characters in {code!r} starting at {cursor}: "
            f"{code[cursor:]!r}"
        )

    return spans


def build_records(
    raw_items: List[Tuple[str, str, List[str]]], prefix: str
) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    for idx, (category, code, tokens) in enumerate(raw_items, start=1):
        spans = compute_and_verify_spans(code, tokens)
        records.append(
            {
                "id": f"{prefix}_{idx:03d}",
                "category": category,
                "code": code,
                "tokens": tokens,
                "spans": spans,
            }
        )
    return records


# ---------------------------------------------------------------------------
# Training Corpus (~180 lines of organic/messy Mini461 code)
# Note: Never uses @, #, $, ~ or any of the reserved OOV identifiers/numbers.
# ---------------------------------------------------------------------------
TRAIN_ITEMS: List[Tuple[str, str, List[str]]] = [
    # Variable declarations & assignments (inconsistent spacing, clunky names)
    ("declaration", "let  x:=0;", ["let", "x", ":=", "0", ";"]),
    ("declaration", "  let y := 1 ;", ["let", "y", ":=", "1", ";"]),
    ("declaration", "let z:= 2;", ["let", "z", ":=", "2", ";"]),
    ("declaration", "let a :=5;", ["let", "a", ":=", "5", ";"]),
    ("declaration", "let b :=   10;", ["let", "b", ":=", "10", ";"]),
    ("declaration", "let c:=15 ;", ["let", "c", ":=", "15", ";"]),
    ("declaration", "let n := 20;", ["let", "n", ":=", "20", ";"]),
    ("declaration", "  let m:=32;", ["let", "m", ":=", "32", ";"]),
    ("declaration", "let i :=0 ;", ["let", "i", ":=", "0", ";"]),
    ("declaration", "let j:= 1;", ["let", "j", ":=", "1", ";"]),
    ("declaration", "let k := 4;", ["let", "k", ":=", "4", ";"]),
    ("declaration", "let sum1:=0;", ["let", "sum1", ":=", "0", ";"]),
    ("declaration", "let tot := 100 ;", ["let", "tot", ":=", "100", ";"]),
    ("declaration", "let cnt := 0;", ["let", "cnt", ":=", "0", ";"]),
    ("declaration", "let lim:=50;", ["let", "lim", ":=", "50", ";"]),
    ("declaration", "let idx := 0 ;", ["let", "idx", ":=", "0", ";"]),
    ("declaration", "let res := 1;", ["let", "res", ":=", "1", ";"]),
    ("declaration", "let tmp:=x;", ["let", "tmp", ":=", "x", ";"]),
    ("declaration", "let prev := 0;", ["let", "prev", ":=", "0", ";"]),
    ("declaration", "let cur:=1;", ["let", "cur", ":=", "1", ";"]),
    ("declaration", "let nxt := prev+cur;", ["let", "nxt", ":=", "prev", "+", "cur", ";"]),
    ("declaration", "let flg := true ;", ["let", "flg", ":=", "true", ";"]),
    ("declaration", "let done :=false;", ["let", "done", ":=", "false", ";"]),
    ("declaration", "let ok := true;", ["let", "ok", ":=", "true", ";"]),
    ("declaration", "let step := 2;", ["let", "step", ":=", "2", ";"]),
    ("declaration", "let foo:=8;", ["let", "foo", ":=", "8", ";"]),
    ("declaration", "let bar := 16;", ["let", "bar", ":=", "16", ";"]),
    ("declaration", "let baz :=64;", ["let", "baz", ":=", "64", ";"]),
    ("declaration", "let d1 := 3;", ["let", "d1", ":=", "3", ";"]),
    ("declaration", "let w := 12 ;", ["let", "w", ":=", "12", ";"]),

    # Arithmetic & compound assignments (uneven spacing, redundant parens)
    ("arithmetic", "x:=x+ 1;", ["x", ":=", "x", "+", "1", ";"]),
    ("arithmetic", "y := y -1 ;", ["y", ":=", "y", "-", "1", ";"]),
    ("arithmetic", "z := x+y;", ["z", ":=", "x", "+", "y", ";"]),
    ("arithmetic", "sum1 := sum1 + i;", ["sum1", ":=", "sum1", "+", "i", ";"]),
    ("arithmetic", "tot:=tot*2;", ["tot", ":=", "tot", "*", "2", ";"]),
    ("arithmetic", "res := (res * i) ;", ["res", ":=", "(", "res", "*", "i", ")", ";"]),
    ("arithmetic", "a := (b+c)* 2;", ["a", ":=", "(", "b", "+", "c", ")", "*", "2", ";"]),
    ("arithmetic", "b:=(a - 3)/4;", ["b", ":=", "(", "a", "-", "3", ")", "/", "4", ";"]),
    ("arithmetic", "c := n%5;", ["c", ":=", "n", "%", "5", ";"]),
    ("arithmetic", "x+=1;", ["x", "+=", "1", ";"]),
    ("arithmetic", "y +=  2;", ["y", "+=", "2", ";"]),
    ("arithmetic", "sum1 += x ;", ["sum1", "+=", "x", ";"]),
    ("arithmetic", "cnt+= 1;", ["cnt", "+=", "1", ";"]),
    ("arithmetic", "idx += step;", ["idx", "+=", "step", ";"]),
    ("arithmetic", "tot-=bar;", ["tot", "-=", "bar", ";"]),
    ("arithmetic", "foo *= 2;", ["foo", "*=", "2", ";"]),
    ("arithmetic", "lim /= 2 ;", ["lim", "/=", "2", ";"]),
    ("arithmetic", "prev:=cur;", ["prev", ":=", "cur", ";"]),
    ("arithmetic", "cur := nxt;", ["cur", ":=", "nxt", ";"]),
    ("arithmetic", "tmp := (x*x) + ( y*y );", ["tmp", ":=", "(", "x", "*", "x", ")", "+", "(", "y", "*", "y", ")", ";"]),
    ("arithmetic", "res := (a + b)-(c * d);", ["res", ":=", "(", "a", "+", "b", ")", "-", "(", "c", "*", "d", ")", ";"]),
    ("arithmetic", "z := x/(y+1) ;", ["z", ":=", "x", "/", "(", "y", "+", "1", ")", ";"]),
    ("arithmetic", "k := (i+j)%m;", ["k", ":=", "(", "i", "+", "j", ")", "%", "m", ";"]),
    ("arithmetic", "n:=n - step;", ["n", ":=", "n", "-", "step", ";"]),
    ("arithmetic", "m += 10;", ["m", "+=", "10", ";"]),

    # Conditionals (given / otherwise)
    ("conditional", "given[x == 0]{", ["given", "[", "x", "==", "0", "]", "{"]),
    ("conditional", "given [ x!=y ] {", ["given", "[", "x", "!=", "y", "]", "{"]),
    ("conditional", "given [a<b]{", ["given", "[", "a", "<", "b", "]", "{"]),
    ("conditional", "given [a <= b] {", ["given", "[", "a", "<=", "b", "]", "{"]),
    ("conditional", "given [ n > 0 ]{", ["given", "[", "n", ">", "0", "]", "{"]),
    ("conditional", "given [cnt>=lim] {", ["given", "[", "cnt", ">=", "lim", "]", "{"]),
    ("conditional", "given [flg and ok] {", ["given", "[", "flg", "and", "ok", "]", "{"]),
    ("conditional", "given [done or flg]{", ["given", "[", "done", "or", "flg", "]", "{"]),
    ("conditional", "given [ not done ] {", ["given", "[", "not", "done", "]", "{"]),
    ("conditional", "given [(x>0) and (y>0)] {", ["given", "[", "(", "x", ">", "0", ")", "and", "(", "y", ">", "0", ")", "]", "{"]),
    ("conditional", "}otherwise{", ["}", "otherwise", "{"]),
    ("conditional", "} otherwise given [x==1] {", ["}", "otherwise", "given", "[", "x", "==", "1", "]", "{"]),
    ("conditional", "} otherwise given[y < 0]{", ["}", "otherwise", "given", "[", "y", "<", "0", "]", "{"]),
    ("conditional", "given [i%2 == 0] { sum1 += i; }", ["given", "[", "i", "%", "2", "==", "0", "]", "{", "sum1", "+=", "i", ";", "}"]),
    ("conditional", "given [b==0]{ return 0 ; }", ["given", "[", "b", "==", "0", "]", "{", "return", "0", ";", "}"]),
    ("conditional", "given [x > max_v] { max_v := x; }", ["given", "[", "x", ">", "max_v", "]", "{", "max_v", ":=", "x", ";", "}"]),
    ("conditional", "given [y < min_v] { min_v := y; }", ["given", "[", "y", "<", "min_v", "]", "{", "min_v", ":=", "y", ";", "}"]),
    ("conditional", "given [idx < sz] { emit idx ; }", ["given", "[", "idx", "<", "sz", "]", "{", "emit", "idx", ";", "}"]),
    ("conditional", "given [ok == false]{ done := true; }", ["given", "[", "ok", "==", "false", "]", "{", "done", ":=", "true", ";", "}"]),
    ("conditional", "given [d1==0] { return baz; }", ["given", "[", "d1", "==", "0", "]", "{", "return", "baz", ";", "}"]),

    # Loops (repeat / while)
    ("loop", "repeat[n]{", ["repeat", "[", "n", "]", "{"]),
    ("loop", "repeat [ 10 ] {", ["repeat", "[", "10", "]", "{"]),
    ("loop", "repeat [cnt+1] {", ["repeat", "[", "cnt", "+", "1", "]", "{"]),
    ("loop", "repeat [lim]{ sum1 += step; }", ["repeat", "[", "lim", "]", "{", "sum1", "+=", "step", ";", "}"]),
    ("loop", "repeat [5] { emit x ; }", ["repeat", "[", "5", "]", "{", "emit", "x", ";", "}"]),
    ("loop", "repeat [k] { x:=x*2; }", ["repeat", "[", "k", "]", "{", "x", ":=", "x", "*", "2", ";", "}"]),
    ("loop", "while[i<n]{", ["while", "[", "i", "<", "n", "]", "{"]),
    ("loop", "while [j >= 0] {", ["while", "[", "j", ">=", "0", "]", "{"]),
    ("loop", "while [not done]{", ["while", "[", "not", "done", "]", "{"]),
    ("loop", "while [idx < lim and ok] {", ["while", "[", "idx", "<", "lim", "and", "ok", "]", "{"]),
    ("loop", "while [cur<=tot] { cur += step ; }", ["while", "[", "cur", "<=", "tot", "]", "{", "cur", "+=", "step", ";", "}"]),
    ("loop", "while [a!=b]{ a+=1; }", ["while", "[", "a", "!=", "b", "]", "{", "a", "+=", "1", ";", "}"]),
    ("loop", "repeat [m] { tot += m; }", ["repeat", "[", "m", "]", "{", "tot", "+=", "m", ";", "}"]),
    ("loop", "repeat [d1] { foo *= 2; }", ["repeat", "[", "d1", "]", "{", "foo", "*=", "2", ";", "}"]),
    ("loop", "while [x > 1] { x/=2; }", ["while", "[", "x", ">", "1", "]", "{", "x", "/=", "2", ";", "}"]),

    # Output (emit) & return statements
    ("io_return", "emit x ;", ["emit", "x", ";"]),
    ("io_return", "emit y;", ["emit", "y", ";"]),
    ("io_return", "  emit sum1;", ["emit", "sum1", ";"]),
    ("io_return", "emit tot;", ["emit", "tot", ";"]),
    ("io_return", "emit res ;", ["emit", "res", ";"]),
    ("io_return", "emit x+y;", ["emit", "x", "+", "y", ";"]),
    ("io_return", "emit a * b;", ["emit", "a", "*", "b", ";"]),
    ("io_return", "emit (n+1);", ["emit", "(", "n", "+", "1", ")", ";"]),
    ("io_return", "emit cnt;", ["emit", "cnt", ";"]),
    ("io_return", "emit flg;", ["emit", "flg", ";"]),
    ("io_return", "return 0;", ["return", "0", ";"]),
    ("io_return", "return 1 ;", ["return", "1", ";"]),
    ("io_return", "return x;", ["return", "x", ";"]),
    ("io_return", "return sum1;", ["return", "sum1", ";"]),
    ("io_return", "return res;", ["return", "res", ";"]),
    ("io_return", "return a+b;", ["return", "a", "+", "b", ";"]),
    ("io_return", "return x * y ;", ["return", "x", "*", "y", ";"]),
    ("io_return", "return ok;", ["return", "ok", ";"]),
    ("io_return", "return true;", ["return", "true", ";"]),
    ("io_return", "return false ;", ["return", "false", ";"]),

    # Functions & calls
    ("function", "fun add(a,b){", ["fun", "add", "(", "a", ",", "b", ")", "{"]),
    ("function", "fun sub(a, b) {", ["fun", "sub", "(", "a", ",", "b", ")", "{"]),
    ("function", "fun mul(x, y){", ["fun", "mul", "(", "x", ",", "y", ")", "{"]),
    ("function", "fun fib(n) {", ["fun", "fib", "(", "n", ")", "{"]),
    ("function", "fun fact(n){", ["fun", "fact", "(", "n", ")", "{"]),
    ("function", "fun max2(a, b) {", ["fun", "max2", "(", "a", ",", "b", ")", "{"]),
    ("function", "fun min2(a, b) {", ["fun", "min2", "(", "a", ",", "b", ")", "{"]),
    ("function", "fun gcd(a,b) {", ["fun", "gcd", "(", "a", ",", "b", ")", "{"]),
    ("function", "fun pow(b, e) {", ["fun", "pow", "(", "b", ",", "e", ")", "{"]),
    ("function", "fun chk(v, lim) {", ["fun", "chk", "(", "v", ",", "lim", ")", "{"]),
    ("function", "let r1 := add(x,y);", ["let", "r1", ":=", "add", "(", "x", ",", "y", ")", ";"]),
    ("function", "let df := sub(a, b) ;", ["let", "df", ":=", "sub", "(", "a", ",", "b", ")", ";"]),
    ("function", "let pr := mul(i, j);", ["let", "pr", ":=", "mul", "(", "i", ",", "j", ")", ";"]),
    ("function", "let f:=fib(10);", ["let", "f", ":=", "fib", "(", "10", ")", ";"]),
    ("function", "let g := gcd(24, 18);", ["let", "g", ":=", "gcd", "(", "24", ",", "18", ")", ";"]),
    ("function", "let p := pow(2,8);", ["let", "p", ":=", "pow", "(", "2", ",", "8", ")", ";"]),
    ("function", "emit add(1, 2);", ["emit", "add", "(", "1", ",", "2", ")", ";"]),
    ("function", "emit max2(x, y);", ["emit", "max2", "(", "x", ",", "y", ")", ";"]),
    ("function", "return fib(n-1)+fib(n-2);", ["return", "fib", "(", "n", "-", "1", ")", "+", "fib", "(", "n", "-", "2", ")", ";"]),
    ("function", "return n * fact(n - 1);", ["return", "n", "*", "fact", "(", "n", "-", "1", ")", ";"]),

    # Array / indexing & quick hacks
    ("indexing", "let a0 := arr[0];", ["let", "a0", ":=", "arr", "[", "0", "]", ";"]),
    ("indexing", "let a1 := arr[i] ;", ["let", "a1", ":=", "arr", "[", "i", "]", ";"]),
    ("indexing", "arr[i]:=x+1;", ["arr", "[", "i", "]", ":=", "x", "+", "1", ";"]),
    ("indexing", "arr[0] := 42;", ["arr", "[", "0", "]", ":=", "42", ";"]),
    ("indexing", "mat[i][j] := 0;", ["mat", "[", "i", "]", "[", "j", "]", ":=", "0", ";"]),
    ("indexing", "sum1 += arr[idx];", ["sum1", "+=", "arr", "[", "idx", "]", ";"]),
    ("indexing", "emit arr[k];", ["emit", "arr", "[", "k", "]", ";"]),
    ("indexing", "let sz := 16;", ["let", "sz", ":=", "16", ";"]),
    ("indexing", "let max_v := 99;", ["let", "max_v", ":=", "99", ";"]),
    ("indexing", "let min_v := 0;", ["let", "min_v", ":=", "0", ";"]),
    ("block", "}", ["}"]),
    ("block", "};", ["}", ";"]),
    ("block", "let item1 := 7;", ["let", "item1", ":=", "7", ";"]),
    ("block", "let item2 := 14;", ["let", "item2", ":=", "14", ";"]),
    ("block", "let nid := 3;", ["let", "nid", ":=", "3", ";"]),
    ("block", "let lcnt := 6;", ["let", "lcnt", ":=", "6", ";"]),
    ("block", "let r_i := 0;", ["let", "r_i", ":=", "0", ";"]),
    ("block", "let c_j := 0;", ["let", "c_j", ":=", "0", ";"]),
    ("block", "let tmp_s := 0;", ["let", "tmp_s", ":=", "0", ";"]),
    ("block", "let out_v := 1;", ["let", "out_v", ":=", "1", ";"]),

    # Multi-statement & messy one-liners
    ("mixed", "let acc:=0; repeat[n]{acc+=1;}", ["let", "acc", ":=", "0", ";", "repeat", "[", "n", "]", "{", "acc", "+=", "1", ";", "}"]),
    ("mixed", "let i := 0 ; while [i<10] { i+=1; }", ["let", "i", ":=", "0", ";", "while", "[", "i", "<", "10", "]", "{", "i", "+=", "1", ";", "}"]),
    ("mixed", "given [x==y]{emit x;}otherwise{emit y;}", ["given", "[", "x", "==", "y", "]", "{", "emit", "x", ";", "}", "otherwise", "{", "emit", "y", ";", "}"]),
    ("mixed", "let a:=3; let b := 4 ; emit a+b;", ["let", "a", ":=", "3", ";", "let", "b", ":=", "4", ";", "emit", "a", "+", "b", ";"]),
    ("mixed", "fun sq(x){return x*x;}", ["fun", "sq", "(", "x", ")", "{", "return", "x", "*", "x", ";", "}"]),
    ("mixed", "fun inc(x) { return x + 1 ; }", ["fun", "inc", "(", "x", ")", "{", "return", "x", "+", "1", ";", "}"]),
    ("mixed", "fun dec(x){ return x-1; }", ["fun", "dec", "(", "x", ")", "{", "return", "x", "-", "1", ";", "}"]),
    ("mixed", "fun is0(x) { return x == 0; }", ["fun", "is0", "(", "x", ")", "{", "return", "x", "==", "0", ";", "}"]),
    ("mixed", "let s := sq(5); emit s;", ["let", "s", ":=", "sq", "(", "5", ")", ";", "emit", "s", ";"]),
    ("mixed", "let d:=0; d:=inc(d); emit d;", ["let", "d", ":=", "0", ";", "d", ":=", "inc", "(", "d", ")", ";", "emit", "d", ";"]),
    ("mixed", "given [a > 0] { a -= 1; } otherwise { a := 0; }", ["given", "[", "a", ">", "0", "]", "{", "a", "-=", "1", ";", "}", "otherwise", "{", "a", ":=", "0", ";", "}"]),
    ("mixed", "repeat [4]{ x+=2; y += 3; }", ["repeat", "[", "4", "]", "{", "x", "+=", "2", ";", "y", "+=", "3", ";", "}"]),
    ("mixed", "let p := 1; repeat [k] { p *= 2; }", ["let", "p", ":=", "1", ";", "repeat", "[", "k", "]", "{", "p", "*=", "2", ";", "}"]),
    ("mixed", "while [cnt > 0] { emit cnt; cnt -= 1; }", ["while", "[", "cnt", ">", "0", "]", "{", "emit", "cnt", ";", "cnt", "-=", "1", ";", "}"]),
    ("mixed", "given [x!=0 and y!=0]{ z := x / y; }", ["given", "[", "x", "!=", "0", "and", "y", "!=", "0", "]", "{", "z", ":=", "x", "/", "y", ";", "}"]),
    ("mixed", "let v := 25; given [v >= 20] { emit v; }", ["let", "v", ":=", "25", ";", "given", "[", "v", ">=", "20", "]", "{", "emit", "v", ";", "}"]),
    ("mixed", "let err:=0; given [err != 0] { return err; }", ["let", "err", ":=", "0", ";", "given", "[", "err", "!=", "0", "]", "{", "return", "err", ";", "}"]),
    ("mixed", "let ptr := 0; while [ptr < sz] { ptr += 1; }", ["let", "ptr", ":=", "0", ";", "while", "[", "ptr", "<", "sz", "]", "{", "ptr", "+=", "1", ";", "}"]),
    ("mixed", "fun abs(v){ given [v<0]{ return 0-v; } return v; }", ["fun", "abs", "(", "v", ")", "{", "given", "[", "v", "<", "0", "]", "{", "return", "0", "-", "v", ";", "}", "return", "v", ";", "}"]),
    ("mixed", "let r := abs(0 - 7); emit r;", ["let", "r", ":=", "abs", "(", "0", "-", "7", ")", ";", "emit", "r", ";"]),
    ("mixed", "let alp := 11; let bet := 22; emit alp+bet;", ["let", "alp", ":=", "11", ";", "let", "bet", ":=", "22", ";", "emit", "alp", "+", "bet", ";"]),
    ("mixed", "let gam := alp * 2; emit gam;", ["let", "gam", ":=", "alp", "*", "2", ";", "emit", "gam", ";"]),
    ("mixed", "let del := bet - alp; return del;", ["let", "del", ":=", "bet", "-", "alp", ";", "return", "del", ";"]),
    ("mixed", "given [del == 11] { emit true; } otherwise { emit false; }", ["given", "[", "del", "==", "11", "]", "{", "emit", "true", ";", "}", "otherwise", "{", "emit", "false", ";", "}"]),
    ("mixed", "repeat [3] { sum1 := sum1 + 5; }", ["repeat", "[", "3", "]", "{", "sum1", ":=", "sum1", "+", "5", ";", "}"]),
    ("mixed", "let li := 0; repeat [8] { li += 1; }", ["let", "li", ":=", "0", ";", "repeat", "[", "8", "]", "{", "li", "+=", "1", ";", "}"]),
    ("mixed", "let sc := 80; given [sc >= 70] { emit 1; }", ["let", "sc", ":=", "80", ";", "given", "[", "sc", ">=", "70", "]", "{", "emit", "1", ";", "}"]),
    ("mixed", "let rm := 17 % 3; emit rm;", ["let", "rm", ":=", "17", "%", "3", ";", "emit", "rm", ";"]),
    ("mixed", "let bt := 1; bt *= 4; emit bt;", ["let", "bt", ":=", "1", ";", "bt", "*=", "4", ";", "emit", "bt", ";"]),
    ("mixed", "let fin := sum1 + tot; return fin;", ["let", "fin", ":=", "sum1", "+", "tot", ";", "return", "fin", ";"]),
]


# ---------------------------------------------------------------------------
# Held-out Evaluation Corpus (~64 lines of organic/messy Mini461 code)
# Stress-tests:
#   1. keyword_prefix_collision
#   2. operator_adjacency
#   3. complex_identifier_case
#   4. oov_unseen_construct
#   5. standard_unseen
# ---------------------------------------------------------------------------
TEST_ITEMS: List[Tuple[str, str, List[str]]] = [
    # 1. Keyword vs. Identifier Prefix Collisions (13 lines)
    ("keyword_prefix_collision", "let  letx:=4;", ["let", "letx", ":=", "4", ";"]),
    ("keyword_prefix_collision", "let given12 := 9 ;", ["let", "given12", ":=", "9", ";"]),
    ("keyword_prefix_collision", "let otherwise1:=0;", ["let", "otherwise1", ":=", "0", ";"]),
    ("keyword_prefix_collision", "let repeat_cnt := 3;", ["let", "repeat_cnt", ":=", "3", ";"]),
    ("keyword_prefix_collision", "let emit_val := letx+1 ;", ["let", "emit_val", ":=", "letx", "+", "1", ";"]),
    ("keyword_prefix_collision", "given [given12>otherwise1]{ emit emit_val; }", ["given", "[", "given12", ">", "otherwise1", "]", "{", "emit", "emit_val", ";", "}"]),
    ("keyword_prefix_collision", "let return_code :=2;", ["let", "return_code", ":=", "2", ";"]),
    ("keyword_prefix_collision", "  let while_idx := 0;", ["let", "while_idx", ":=", "0", ";"]),
    ("keyword_prefix_collision", "let fun_ptr:= 1;", ["let", "fun_ptr", ":=", "1", ";"]),
    ("keyword_prefix_collision", "let true_flag := false ;", ["let", "true_flag", ":=", "false", ";"]),
    ("keyword_prefix_collision", "let false_alarm:=true;", ["let", "false_alarm", ":=", "true", ";"]),
    ("keyword_prefix_collision", "let and_mask := 15;", ["let", "and_mask", ":=", "15", ";"]),
    ("keyword_prefix_collision", "let not_ready := not true_flag;", ["let", "not_ready", ":=", "not", "true_flag", ";"]),

    # 2. No-Whitespace Operator Adjacency (14 lines)
    ("operator_adjacency", "x:=y;", ["x", ":=", "y", ";"]),
    ("operator_adjacency", "repeat[n+007]{x+=1;}", ["repeat", "[", "n", "+", "007", "]", "{", "x", "+=", "1", ";", "}"]),
    ("operator_adjacency", "let a:=b+c*2;", ["let", "a", ":=", "b", "+", "c", "*", "2", ";"]),
    ("operator_adjacency", "given[x==y]{z:=x+y;}otherwise{z:=x-y;}", ["given", "[", "x", "==", "y", "]", "{", "z", ":=", "x", "+", "y", ";", "}", "otherwise", "{", "z", ":=", "x", "-", "y", ";", "}"]),
    ("operator_adjacency", "while[i<=10]{sum1+=i;i+=1;}", ["while", "[", "i", "<=", "10", "]", "{", "sum1", "+=", "i", ";", "i", "+=", "1", ";", "}"]),
    ("operator_adjacency", "a-=b;c*=3;d/=4;", ["a", "-=", "b", ";", "c", "*=", "3", ";", "d", "/=", "4", ";"]),
    ("operator_adjacency", "given[a!=b and c>=0]{emit a%b;}", ["given", "[", "a", "!=", "b", "and", "c", ">=", "0", "]", "{", "emit", "a", "%", "b", ";", "}"]),
    ("operator_adjacency", "let res:=(x+1)*(y-2);", ["let", "res", ":=", "(", "x", "+", "1", ")", "*", "(", "y", "-", "2", ")", ";"]),
    ("operator_adjacency", "arr[i+1]:=arr[i]*2;", ["arr", "[", "i", "+", "1", "]", ":=", "arr", "[", "i", "]", "*", "2", ";"]),
    ("operator_adjacency", "fun f(u,v){return u+v;}", ["fun", "f", "(", "u", ",", "v", ")", "{", "return", "u", "+", "v", ";", "}"]),
    ("operator_adjacency", "emit f(3,4);", ["emit", "f", "(", "3", ",", "4", ")", ";"]),
    ("operator_adjacency", "x:=007+008;", ["x", ":=", "007", "+", "008", ";"]),
    ("operator_adjacency", "given[k<100]{k+=10;}", ["given", "[", "k", "<", "100", "]", "{", "k", "+=", "10", ";", "}"]),
    ("operator_adjacency", "return(a+b)/2;", ["return", "(", "a", "+", "b", ")", "/", "2", ";"]),

    # 3. Complex Identifier Characters & Case Sensitivity (13 lines)
    ("complex_identifier_case", "emit x'_1';", ["emit", "x'_1'", ";"]),
    ("complex_identifier_case", "LeT7 := 3;", ["LeT7", ":=", "3", ";"]),
    ("complex_identifier_case", "let x' := 5 ;", ["let", "x'", ":=", "5", ";"]),
    ("complex_identifier_case", "let x'':=x'+1;", ["let", "x''", ":=", "x'", "+", "1", ";"]),
    ("complex_identifier_case", "let _tmp_0' := 12;", ["let", "_tmp_0'", ":=", "12", ";"]),
    ("complex_identifier_case", "Given_Val := LeT7*2;", ["Given_Val", ":=", "LeT7", "*", "2", ";"]),
    ("complex_identifier_case", "OTHERWISE_2:=Given_Val - 1;", ["OTHERWISE_2", ":=", "Given_Val", "-", "1", ";"]),
    ("complex_identifier_case", "let CamelCaseVar := 42 ;", ["let", "CamelCaseVar", ":=", "42", ";"]),
    ("complex_identifier_case", "let snake_v2':=CamelCaseVar;", ["let", "snake_v2'", ":=", "CamelCaseVar", ";"]),
    ("complex_identifier_case", "given [x'_1'!=LeT7]{ emit x'_1'; }", ["given", "[", "x'_1'", "!=", "LeT7", "]", "{", "emit", "x'_1'", ";", "}"]),
    ("complex_identifier_case", "repeat [2] { _tmp_0'+=1; }", ["repeat", "[", "2", "]", "{", "_tmp_0'", "+=", "1", ";", "}"]),
    ("complex_identifier_case", "fun Eval_Node'(arg_A){ return arg_A+1; }", ["fun", "Eval_Node'", "(", "arg_A", ")", "{", "return", "arg_A", "+", "1", ";", "}"]),
    ("complex_identifier_case", "emit Eval_Node'(snake_v2');", ["emit", "Eval_Node'", "(", "snake_v2'", ")", ";"]),

    # 4. Out-of-Vocabulary (OOV) / Unseen Construct Split (14 lines)
    ("oov_unseen_construct", "let zeta_oov:=98765;", ["let", "zeta_oov", ":=", "98765", ";"]),
    ("oov_unseen_construct", "let omega_99' := 4096 ;", ["let", "omega_99'", ":=", "4096", ";"]),
    ("oov_unseen_construct", "let qux_val := 31337;", ["let", "qux_val", ":=", "31337", ";"]),
    ("oov_unseen_construct", "let kappax:=@zeta_oov;", ["let", "kappax", ":=", "@", "zeta_oov", ";"]),
    ("oov_unseen_construct", "let sig_ptr := #omega_99';", ["let", "sig_ptr", ":=", "#", "omega_99'", ";"]),
    ("oov_unseen_construct", "emit $qux_val ;", ["emit", "$", "qux_val", ";"]),
    ("oov_unseen_construct", "let inv_bits := ~8191;", ["let", "inv_bits", ":=", "~", "8191", ";"]),
    ("oov_unseen_construct", "zeta_oov := @kappax+#sig_ptr;", ["zeta_oov", ":=", "@", "kappax", "+", "#", "sig_ptr", ";"]),
    ("oov_unseen_construct", "given [$zeta_oov > 4096]{ emit ~inv_bits; }", ["given", "[", "$", "zeta_oov", ">", "4096", "]", "{", "emit", "~", "inv_bits", ";", "}"]),
    ("oov_unseen_construct", "omega_99'+=31337;", ["omega_99'", "+=", "31337", ";"]),
    ("oov_unseen_construct", "repeat [4] { qux_val := ~qux_val; }", ["repeat", "[", "4", "]", "{", "qux_val", ":=", "~", "qux_val", ";", "}"]),
    ("oov_unseen_construct", "emit @#$;", ["emit", "@", "#", "$", ";"]),
    ("oov_unseen_construct", "let tag_sym := $98765;", ["let", "tag_sym", ":=", "$", "98765", ";"]),
    ("oov_unseen_construct", "return @zeta_oov ;", ["return", "@", "zeta_oov", ";"]),

    # 5. Standard Held-Out Mini461 Baseline (10 lines)
    ("standard_unseen", "let prod:=1; repeat [6]{ prod *= 3; }", ["let", "prod", ":=", "1", ";", "repeat", "[", "6", "]", "{", "prod", "*=", "3", ";", "}"]),
    ("standard_unseen", "fun avg(a,b){ return (a+b)/2; }", ["fun", "avg", "(", "a", ",", "b", ")", "{", "return", "(", "a", "+", "b", ")", "/", "2", ";", "}"]),
    ("standard_unseen", "let mid := avg(12, 28) ; emit mid;", ["let", "mid", ":=", "avg", "(", "12", ",", "28", ")", ";", "emit", "mid", ";"]),
    ("standard_unseen", "given [mid >= 20] { emit 1; } otherwise { emit 0; }", ["given", "[", "mid", ">=", "20", "]", "{", "emit", "1", ";", "}", "otherwise", "{", "emit", "0", ";", "}"]),
    ("standard_unseen", "while [lim > 1] { lim/=2; emit lim; }", ["while", "[", "lim", ">", "1", "]", "{", "lim", "/=", "2", ";", "emit", "lim", ";", "}"]),
    ("standard_unseen", "let rem := 29%6; return rem;", ["let", "rem", ":=", "29", "%", "6", ";", "return", "rem", ";"]),
    ("standard_unseen", "arr[3] := arr[1]+arr[2];", ["arr", "[", "3", "]", ":=", "arr", "[", "1", "]", "+", "arr", "[", "2", "]", ";"]),
    ("standard_unseen", "given [not ok or done] { return 0; }", ["given", "[", "not", "ok", "or", "done", "]", "{", "return", "0", ";", "}"]),
    ("standard_unseen", "let st2 := 4; cnt += st2;", ["let", "st2", ":=", "4", ";", "cnt", "+=", "st2", ";"]),
    ("standard_unseen", "emit cnt + mid ;", ["emit", "cnt", "+", "mid", ";"]),
]


def audit_corpus(
    train_records: List[Dict[str, object]],
    test_records: List[Dict[str, object]],
) -> None:
    """Verify zero train/test line leakage and strict OOV isolation."""
    train_codes = {str(r["code"]) for r in train_records}
    test_codes = {str(r["code"]) for r in test_records}
    overlap = train_codes & test_codes
    if overlap:
        raise AssertionError(f"Train/test line leakage detected: {overlap}")

    train_text = "\n".join(train_codes)
    rare_chars = ["@", "#", "$", "~"]
    for ch in rare_chars:
        if ch in train_text:
            raise AssertionError(f"Rare OOV character {ch!r} leaked into train.json!")

    oov_tokens = {
        "zeta_oov",
        "omega_99'",
        "qux_val",
        "kappax",
        "sig_ptr",
        "inv_bits",
        "tag_sym",
        "98765",
        "4096",
        "31337",
        "8191",
    }
    train_vocab = {tok for r in train_records for tok in r["tokens"]}  # type: ignore[index]
    leaked_oov = oov_tokens & train_vocab
    if leaked_oov:
        raise AssertionError(f"OOV tokens leaked into train.json: {leaked_oov}")


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    train_records = build_records(TRAIN_ITEMS, prefix="train")
    test_records = build_records(TEST_ITEMS, prefix="test")

    audit_corpus(train_records, test_records)

    train_path = out_dir / "train.json"
    test_path = out_dir / "test.json"

    train_path.write_text(json.dumps(train_records, indent=2) + "\n", encoding="utf-8")
    test_path.write_text(json.dumps(test_records, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {len(train_records)} lines to {train_path}")
    print(f"Wrote {len(test_records)} lines to {test_path}")

    counts: Dict[str, int] = {}
    for rec in test_records:
        cat = str(rec["category"])
        counts[cat] = counts.get(cat, 0) + 1
    print("Test category breakdown:", counts)


if __name__ == "__main__":
    main()
