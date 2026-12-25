#!/usr/bin/env node
'use strict';

const fs = require('fs');
const path = require('path');
const os = require('os');
const crypto = require('crypto');
const { execSync, execFileSync } = require('child_process');

class LxDiagnostic extends Error {
  constructor(kind, message, file, line, col, spanLen = 1, hint = '') {
    super(message);
    this.kind = kind;
    this.file = file;
    this.line = line;
    this.col = col;
    this.spanLen = Math.max(1, spanLen);
    this.hint = hint;
  }
}

function formatDiagnostic(err, sourceText) {
  const lines = [];
  lines.push(`  File "${err.file}", line ${err.line}`);
  if (err.line > 0 && sourceText) {
    const srcLines = sourceText.split(/\r?\n/);
    const offLine = srcLines[err.line - 1];
    if (offLine !== undefined) {
      lines.push(`    ${offLine}`);
      lines.push(`    ${' '.repeat(Math.max(0, err.col - 1))}${'^'.repeat(err.spanLen)}`);
    }
  }
  lines.push(`${err.kind}: ${err.message}`);
  if (err.hint) {
    lines.push(`Hint: ${err.hint}`);
  }
  return lines.join('\n');
}

function editDistance(a, b) {
  const dp = Array.from({ length: a.length + 1 }, () => Array(b.length + 1).fill(0));
  for (let i = 0; i <= a.length; i++) dp[i][0] = i;
  for (let j = 0; j <= b.length; j++) dp[0][j] = j;
  for (let i = 1; i <= a.length; i++) {
    for (let j = 1; j <= b.length; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
    }
  }
  return dp[a.length][b.length];
}

// ---- 0. Turkish UTF-8 Helpers ----
function trUpper(str) {
  return String(str).replace(/i/g, 'İ').replace(/ı/g, 'I').toLocaleUpperCase('tr-TR');
}
function trLower(str) {
  return String(str).replace(/I/g, 'ı').replace(/İ/g, 'i').toLocaleLowerCase('tr-TR');
}
function trTitle(str) {
  let newWord = true;
  let out = '';
  for (const ch of Array.from(String(str))) {
    if (/[\p{L}\p{N}]/u.test(ch)) {
      out += newWord ? trUpper(ch) : trLower(ch);
      newWord = false;
    } else {
      out += ch;
      newWord = true;
    }
  }
  return out;
}
function trCapitalize(str) {
  let first = true;
  let out = '';
  for (const ch of Array.from(String(str))) {
    if (first && /[\p{L}\p{N}]/u.test(ch)) {
      out += trUpper(ch);
      first = false;
    } else {
      out += first ? ch : trLower(ch);
      if (/[\p{L}\p{N}]/u.test(ch)) first = false;
    }
  }
  return out;
}
function trFold(str) {
  const map = { 'ç':'c','Ç':'c','ğ':'g','Ğ':'g','ı':'i','İ':'i','I':'i','ö':'o','Ö':'o','ş':'s','Ş':'s','ü':'u','Ü':'u','â':'a','Â':'a','î':'i','Î':'i','û':'u','Û':'u' };
  let out = '';
  for (const ch of Array.from(String(str))) {
    out += map[ch] || (ch >= 'A' && ch <= 'Z' ? ch.toLowerCase() : ch);
  }
  return out;
}
function trSlug(str) {
  return trFold(str).toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '');
}
const TR_RANK = {
  a:10, â:11, b:20, c:30, ç:31, d:40, e:50, f:60, g:70, ğ:71, h:80, ı:90, i:91, î:92,
  j:100, k:110, l:120, m:130, n:140, o:150, ö:151, p:160, q:165, r:170, s:180, ş:181,
  t:190, u:200, ü:201, û:202, v:210, w:215, x:220, y:230, z:240
};
function trCompare(a, b) {
  const ca = Array.from(trLower(a));
  const cb = Array.from(trLower(b));
  const n = Math.min(ca.length, cb.length);
  for (let i = 0; i < n; i++) {
    const ra = TR_RANK[ca[i]] !== undefined ? TR_RANK[ca[i]] : 1000 + (ca[i].codePointAt(0) & 0xFFFF);
    const rb = TR_RANK[cb[i]] !== undefined ? TR_RANK[cb[i]] : 1000 + (cb[i].codePointAt(0) & 0xFFFF);
    if (ra !== rb) return ra < rb ? -1 : 1;
  }
  if (ca.length !== cb.length) return ca.length < cb.length ? -1 : 1;
  return 0;
}
function trIsVowel(ch) {
  const s = Array.from(trLower(ch));
  return s.length > 0 && 'aeıioöuü'.includes(s[0]);
}
function trCountVowels(str) {
  let n = 0;
  for (const ch of Array.from(String(str))) if (trIsVowel(ch)) n++;
  return n;
}
function trWordCount(str) {
  const t = String(str).trim();
  return t ? t.split(/\s+/u).length : 0;
}
function trNumberToWords(num) {
  const n = BigInt(Math.trunc(Number(num) || 0));
  if (n === 0n) return 'sıfır';
  const ones = ['', 'bir', 'iki', 'üç', 'dört', 'beş', 'altı', 'yedi', 'sekiz', 'dokuz'];
  const tens = ['', 'on', 'yirmi', 'otuz', 'kırk', 'elli', 'altmış', 'yetmiş', 'seksen', 'doksan'];
  const scales = ['', 'bin', 'milyon', 'milyar', 'trilyon', 'katrilyon'];
  const sign = n < 0n ? 'eksi ' : '';
  let val = n < 0n ? -n : n;
  const parts = [];
  let scaleIdx = 0;
  while (val > 0n && scaleIdx < scales.length) {
    const group = Number(val % 1000n);
    val /= 1000n;
    if (group > 0) {
      const gp = [];
      const h = Math.floor(group / 100);
      const t = Math.floor((group % 100) / 10);
      const o = group % 10;
      if (h === 1) gp.push('yüz');
      else if (h > 1) { gp.push(ones[h]); gp.push('yüz'); }
      if (t > 0) gp.push(tens[t]);
      if (o > 0 && !(scaleIdx === 1 && group === 1)) gp.push(ones[o]);
      if (scaleIdx > 0) gp.push(scales[scaleIdx]);
      for (let k = gp.length - 1; k >= 0; k--) parts.push(gp[k]);
    }
    scaleIdx++;
  }
  return sign + parts.reverse().join(' ');
}

// ---- 1. Lexer ----
const KEYWORDS = new Set([
  'package', 'import', 'export', 'fn', 'class', 'enum', 'match', 'case', 'default',
  'try', 'catch', 'throw', 'return', 'if', 'else', 'while', 'for', 'in',
  'break', 'continue', 'new', 'this', 'true', 'false', 'null', 'var', 'const',
  'int', 'float', 'str', 'bool', 'void'
]);

const TYPE_KEYWORDS = new Set(['int', 'float', 'str', 'bool', 'void', 'var', 'dyn', 'map']);

function tokenize(source, fileLabel = '<input>') {
  const tokens = [];
  let i = 0;
  let line = 1;
  let col = 1;
  const len = source.length;

  const peek = (off = 0) => source[i + off];
  const adv = () => {
    const ch = source[i++];
    if (ch === '\n') { line++; col = 1; } else { col++; }
    return ch;
  };

  while (i < len) {
    const ch = peek();
    if (/\s/.test(ch)) { adv(); continue; }
    if (ch === '/' && peek(1) === '/') {
      while (i < len && peek() !== '\n') adv();
      continue;
    }
    if (ch === '/' && peek(1) === '*') {
      const sl = line, sc = col;
      adv(); adv();
      let closed = false;
      while (i < len) {
        if (peek() === '*' && peek(1) === '/') { adv(); adv(); closed = true; break; }
        adv();
      }
      if (!closed) {
        throw new LxDiagnostic('SyntaxError', 'unterminated block comment', fileLabel, sl, sc, 2, "Add '*/' to close the comment.");
      }
      continue;
    }

    const span = { line, col };
    if (ch === '"') {
      adv();
      let out = '';
      let closed = false;
      while (i < len) {
        const c = adv();
        if (c === '"') { closed = true; break; }
        if (c === '\\') {
          const esc = adv();
          if (esc === 'n') out += '\n';
          else if (esc === 'r') out += '\r';
          else if (esc === 't') out += '\t';
          else if (esc === 'b') out += '\b';
          else if (esc === 'f') out += '\f';
          else if (esc === '\\') out += '\\';
          else if (esc === '"') out += '"';
          else if (esc === "'") out += "'";
          else if (esc === '0') out += '\0';
          else if (esc === 'x') {
            let hx = '';
            for (let k = 0; k < 2 && i < len && /[0-9a-fA-F]/.test(peek()); k++) hx += adv();
            if (hx.length !== 2) throw new LxDiagnostic('SyntaxError', 'invalid \\xHH hex escape', fileLabel, line, col - 1, 2);
            out += String.fromCharCode(parseInt(hx, 16));
          } else if (esc === 'u') {
            if (peek() !== '{') throw new LxDiagnostic('SyntaxError', "expected '{' after \\u", fileLabel, line, col - 1, 2);
            adv();
            let hx = '';
            while (i < len && peek() !== '}') {
              const hc = adv();
              if (!/[0-9a-fA-F]/.test(hc)) throw new LxDiagnostic('SyntaxError', 'invalid digit in \\u{...} escape', fileLabel, line, col - 1, 1);
              hx += hc;
            }
            if (peek() !== '}') throw new LxDiagnostic('SyntaxError', 'unterminated \\u{...} escape', fileLabel, line, col - 1, 1);
            adv();
            if (!hx || hx.length > 6) throw new LxDiagnostic('SyntaxError', 'invalid \\u{...} codepoint', fileLabel, line, col - 1, 2);
            const cp = parseInt(hx, 16);
            if (cp > 0x10FFFF) throw new LxDiagnostic('SyntaxError', 'Unicode codepoint out of range', fileLabel, line, col - 1, 2);
            out += String.fromCodePoint(cp);
          } else throw new LxDiagnostic('SyntaxError', `unknown escape '\\${esc}'`, fileLabel, line, col - 1, 2);
        } else if (c === '\n') {
          throw new LxDiagnostic('SyntaxError', 'unterminated string literal', fileLabel, span.line, span.col, 1, 'You might have forgotten a closing \'"\' quote.');
        } else {
          out += c;
        }
      }
      if (!closed) {
        throw new LxDiagnostic('SyntaxError', 'unterminated string literal', fileLabel, span.line, span.col, 1, 'You might have forgotten a closing \'"\' quote.');
      }
      tokens.push({ type: 'STR', value: out, span });
      continue;
    }

    if (/[0-9]/.test(ch)) {
      if (ch === '0' && (peek(1) === 'x' || peek(1) === 'X')) {
        adv(); adv();
        let hex = '';
        while (i < len && /[0-9a-fA-F_]/.test(peek())) {
          const nc = adv();
          if (nc !== '_') hex += nc;
        }
        if (!hex) throw new LxDiagnostic('SyntaxError', 'invalid hex literal', fileLabel, span.line, span.col, 2);
        tokens.push({ type: 'INT', value: parseInt(hex, 16), span });
        continue;
      }
      if (ch === '0' && (peek(1) === 'b' || peek(1) === 'B')) {
        adv(); adv();
        let bin = '';
        while (i < len && /[01_]/.test(peek())) {
          const nc = adv();
          if (nc !== '_') bin += nc;
        }
        if (!bin) throw new LxDiagnostic('SyntaxError', 'invalid binary literal', fileLabel, span.line, span.col, 2);
        tokens.push({ type: 'INT', value: parseInt(bin, 2), span });
        continue;
      }
      if (ch === '0' && (peek(1) === 'o' || peek(1) === 'O')) {
        adv(); adv();
        let oct = '';
        while (i < len && /[0-7_]/.test(peek())) {
          const nc = adv();
          if (nc !== '_') oct += nc;
        }
        if (!oct) throw new LxDiagnostic('SyntaxError', 'invalid octal literal', fileLabel, span.line, span.col, 2);
        tokens.push({ type: 'INT', value: parseInt(oct, 8), span });
        continue;
      }
      let num = '';
      let isFloat = false;
      while (i < len) {
        if (/[0-9]/.test(peek())) num += adv();
        else if (peek() === '_') adv();
        else if (peek() === '.' && !isFloat && /[0-9]/.test(peek(1) || '')) {
          isFloat = true;
          num += adv();
        } else break;
      }
      tokens.push({ type: isFloat ? 'FLOAT' : 'INT', value: Number(num), span });
      continue;
    }

    if (/[\p{L}_]/u.test(ch)) {
      let word = '';
      while (i < len && /[\p{L}\p{N}_]/u.test(peek())) word += adv();
      tokens.push({ type: KEYWORDS.has(word) ? word.toUpperCase() : 'IDENT', value: word, span });
      continue;
    }

    const two = ch + (peek(1) || '');
    if (['**', '+=', '-=', '*=', '/=', '%=', '++', '--', '==', '!=', '<=', '>=', '&&', '||', '->', '..'].includes(two)) {
      adv(); adv();
      tokens.push({ type: two, value: two, span });
      continue;
    }
    if ('+-*/%=<>!(){}[],.;:?'.includes(ch)) {
      adv();
      tokens.push({ type: ch, value: ch, span });
      continue;
    }
    throw new LxDiagnostic('SyntaxError', `unexpected character '${ch}'`, fileLabel, span.line, span.col, 1);
  }
  tokens.push({ type: 'EOF', value: '', span: { line, col } });
  return tokens;
}

// ---- 2. Parser ----
class Parser {
  constructor(tokens, fileLabel) {
    this.tokens = tokens;
    this.pos = 0;
    this.fileLabel = fileLabel;
  }
  peek(off = 0) { return this.tokens[Math.min(this.pos + off, this.tokens.length - 1)]; }
  adv() {
    const t = this.peek();
    if (t.type !== 'EOF') this.pos++;
    return t;
  }
  check(type) { return this.peek().type === type; }
  expect(type, msg, hint = '') {
    if (this.check(type)) return this.adv();
    const t = this.peek();
    let h = hint;
    if (!h && type === ';') {
      const prev = this.pos > 0 ? this.tokens[this.pos - 1] : t;
      h = `You might have forgotten a semicolon ';' at the end of line ${prev.span.line}.`;
    }
    throw new LxDiagnostic(
      'SyntaxError',
      `expected ${msg || type}, found '${t.value || 'EOF'}'`,
      this.fileLabel,
      t.span.line,
      t.span.col,
      String(t.value || ' ').length,
      h
    );
  }
  expectIdent(msg) {
    const t = this.adv();
    if (t.type === 'IDENT') return t.value;
    throw new LxDiagnostic(
      'SyntaxError',
      `expected ${msg || 'identifier'}, found '${t.value || 'EOF'}'`,
      this.fileLabel,
      t.span.line,
      t.span.col,
      String(t.value || ' ').length
    );
  }
  parseDotted() {
    const parts = [this.expectIdent('module identifier')];
    let lastSpan = this.tokens[this.pos - 1].span;
    while (this.check('.')) {
      this.adv();
      parts.push(this.expectIdent('module segment'));
      lastSpan = this.tokens[this.pos - 1].span;
    }
    return { parts, lastSpan };
  }
  startsType() {
    const t = this.peek();
    if (TYPE_KEYWORDS.has(t.value)) return true;
    if (t.type === 'IDENT') {
      const next = this.peek(1).type;
      return next === 'IDENT' || (next === '[' && this.peek(2).type === ']');
    }
    return false;
  }
  parseType() {
    const t = this.adv();
    let ty = t.value;
    while (this.check('[') && this.peek(1).type === ']') {
      this.adv(); this.adv();
      ty += '[]';
    }
    return ty;
  }
  parseProgram() {
    let pkg = null;
    let pkgSpan = { line: 1, col: 1 };
    const imports = [];
    const enums = [];
    const functions = [];
    const classes = [];
    const topStmts = [];
    if (this.check('PACKAGE')) {
      this.adv();
      const res = this.parseDotted();
      pkg = res.parts;
      pkgSpan = res.lastSpan;
      this.expect(';', "';'");
    }
    while (this.check('IMPORT')) {
      this.adv();
      imports.push(this.parseDotted().parts);
      this.expect(';', "';'");
    }
    while (!this.check('EOF')) {
      if (this.check('EXPORT')) { this.adv(); functions.push(this.parseFn()); }
      else if (this.check('ENUM')) enums.push(this.parseEnum());
      else if (this.check('FN')) functions.push(this.parseFn());
      else if (this.check('CLASS')) classes.push(this.parseClass());
      else topStmts.push(this.parseStmt());
    }
    return { pkg, pkgSpan, imports, enums, functions, classes, topStmts };
  }
  parseEnum() {
    this.expect('ENUM');
    const name = this.expectIdent('enum name');
    this.expect('{');
    const variants = [];
    while (!this.check('}') && !this.check('EOF')) {
      variants.push(this.expectIdent('enum variant'));
      if (this.check(',')) this.adv(); else break;
    }
    this.expect('}');
    return { name, variants };
  }
  parseFn() {
    this.expect('FN');
    const name = this.expectIdent('function name');
    this.expect('(');
    const params = [];
    if (!this.check(')')) {
      do {
        const ty = this.parseType();
        const pname = this.expectIdent('parameter name');
        params.push({ ty, name: pname });
        if (this.check(',')) this.adv(); else break;
      } while (true);
    }
    this.expect(')');
    let retTy = 'void';
    if (this.check('->')) { this.adv(); retTy = this.parseType(); }
    const body = this.parseBlock();
    return { name, params, retTy, body };
  }
  parseClass() {
    this.expect('CLASS');
    const name = this.expectIdent('class name');
    this.expect('{');
    const fields = [];
    const methods = [];
    while (!this.check('}') && !this.check('EOF')) {
      if (this.check('FN')) methods.push(this.parseFn());
      else {
        const ty = this.parseType();
        const fname = this.expectIdent('field name');
        this.expect(';');
        fields.push({ ty, name: fname });
      }
    }
    this.expect('}');
    return { name, fields, methods };
  }
  parseBlock() {
    this.expect('{');
    const stmts = [];
    while (!this.check('}') && !this.check('EOF')) stmts.push(this.parseStmt());
    this.expect('}', "'}'", "You might have an unclosed '{' block.");
    return stmts;
  }
  parseStmt() {
    const span = this.peek().span;
    if (this.check('CONST')) {
      this.adv();
      const ty = this.startsType() ? this.parseType() : 'var';
      const name = this.expectIdent('constant name');
      this.expect('=');
      const init = this.parseExpr();
      this.expect(';');
      return { kind: 'VarDecl', ty, name, isConst: true, init, span };
    }
    if (this.startsType()) {
      const ty = this.parseType();
      const name = this.expectIdent('variable name');
      let init = null;
      if (this.check('=')) { this.adv(); init = this.parseExpr(); }
      this.expect(';');
      return { kind: 'VarDecl', ty, name, isConst: false, init, span };
    }
    if (this.check('RETURN')) {
      this.adv();
      const value = this.check(';') ? null : this.parseExpr();
      this.expect(';');
      return { kind: 'Return', value, span };
    }
    if (this.check('THROW')) {
      this.adv();
      const value = this.parseExpr();
      this.expect(';');
      return { kind: 'Throw', value, span };
    }
    if (this.check('TRY')) {
      this.adv();
      const tryBody = this.parseBlock();
      this.expect('CATCH', "'catch'");
      this.expect('(');
      const errName = this.expectIdent('catch variable');
      this.expect(')');
      const catchBody = this.parseBlock();
      return { kind: 'Try', tryBody, errName, catchBody, span };
    }
    if (this.check('IF')) {
      this.adv(); this.expect('(');
      const cond = this.parseExpr();
      this.expect(')');
      const thenBranch = this.parseBlock();
      let elseBranch = null;
      if (this.check('ELSE')) {
        this.adv();
        elseBranch = this.check('IF') ? [this.parseStmt()] : this.parseBlock();
      }
      return { kind: 'If', cond, thenBranch, elseBranch, span };
    }
    if (this.check('MATCH')) {
      this.adv(); this.expect('(');
      const subject = this.parseExpr();
      this.expect(')'); this.expect('{');
      const cases = [];
      let defaultBody = null;
      while (!this.check('}') && !this.check('EOF')) {
        if (this.check('CASE')) {
          this.adv();
          const pattern = this.parseExpr();
          this.expect(':');
          cases.push({ pattern, body: this.parseBlock() });
        } else if (this.check('DEFAULT')) {
          this.adv();
          this.expect(':');
          defaultBody = this.parseBlock();
        } else {
          const t = this.peek();
          throw new LxDiagnostic('SyntaxError', "expected 'case' or 'default' inside match", this.fileLabel, t.span.line, t.span.col);
        }
      }
      this.expect('}');
      return { kind: 'Match', subject, cases, defaultBody, span };
    }
    if (this.check('WHILE')) {
      this.adv(); this.expect('(');
      const cond = this.parseExpr();
      this.expect(')');
      return { kind: 'While', cond, body: this.parseBlock(), span };
    }
    if (this.check('FOR')) {
      this.adv(); this.expect('(');
      if (this.check('IDENT') && this.peek(1).type === 'IN') {
        const varName = this.expectIdent('loop var');
        this.expect('IN');
        const first = this.parseExpr();
        if (this.check('..')) {
          this.adv();
          const end = this.parseExpr();
          this.expect(')');
          return { kind: 'ForRange', varName, start: first, end, body: this.parseBlock(), span };
        }
        this.expect(')');
        return { kind: 'ForIn', varName, iterable: first, body: this.parseBlock(), span };
      }
      const init = this.check(';') ? (this.adv(), null) : this.parseStmt();
      const cond = this.check(';') ? null : this.parseExpr();
      this.expect(';');
      const step = this.check(')') ? null : this.parseAssignOrExprNoSemi();
      this.expect(')');
      return { kind: 'For', init, cond, step, body: this.parseBlock(), span };
    }
    if (this.check('BREAK')) { this.adv(); this.expect(';'); return { kind: 'Break', span }; }
    if (this.check('CONTINUE')) { this.adv(); this.expect(';'); return { kind: 'Continue', span }; }
    const s = this.parseAssignOrExprNoSemi();
    this.expect(';');
    return s;
  }
  parseAssignOrExprNoSemi() {
    const span = this.peek().span;
    const lhs = this.parseExpr();
    const ops = { '=': '=', '+=': '+=', '-=': '-=', '*=': '*=', '/=': '/=', '%=': '%=' };
    if (ops[this.peek().type]) {
      const op = this.adv().type;
      return { kind: 'Assign', target: lhs, op, value: this.parseExpr(), span };
    }
    if (this.check('++')) {
      this.adv();
      return { kind: 'Assign', target: lhs, op: '+=', value: { kind: 'Lit', value: 1, span }, span };
    }
    if (this.check('--')) {
      this.adv();
      return { kind: 'Assign', target: lhs, op: '-=', value: { kind: 'Lit', value: 1, span }, span };
    }
    return { kind: 'ExprStmt', expr: lhs, span };
  }
  parseExpr() { return this.parseTernary(); }
  parseTernary() {
    const cond = this.parseOr();
    if (this.check('?')) {
      const span = this.adv().span;
      const thenExpr = this.parseExpr();
      this.expect(':');
      const elseExpr = this.parseTernary();
      return { kind: 'Ternary', cond, thenExpr, elseExpr, span };
    }
    return cond;
  }
  parseOr() {
    let e = this.parseAnd();
    while (this.check('||')) { const t = this.adv(); e = { kind: 'Bin', op: t.type, lhs: e, rhs: this.parseAnd(), span: t.span }; }
    return e;
  }
  parseAnd() {
    let e = this.parseEq();
    while (this.check('&&')) { const t = this.adv(); e = { kind: 'Bin', op: t.type, lhs: e, rhs: this.parseEq(), span: t.span }; }
    return e;
  }
  parseEq() {
    let e = this.parseCmp();
    while (this.check('==') || this.check('!=')) { const t = this.adv(); e = { kind: 'Bin', op: t.type, lhs: e, rhs: this.parseCmp(), span: t.span }; }
    return e;
  }
  parseCmp() {
    let e = this.parseTerm();
    while (['<', '<=', '>', '>='].includes(this.peek().type)) { const t = this.adv(); e = { kind: 'Bin', op: t.type, lhs: e, rhs: this.parseTerm(), span: t.span }; }
    return e;
  }
  parseTerm() {
    let e = this.parseFactor();
    while (this.check('+') || this.check('-')) { const t = this.adv(); e = { kind: 'Bin', op: t.type, lhs: e, rhs: this.parseFactor(), span: t.span }; }
    return e;
  }
  parseFactor() {
    let e = this.parsePower();
    while (['*', '/', '%'].includes(this.peek().type)) { const t = this.adv(); e = { kind: 'Bin', op: t.type, lhs: e, rhs: this.parsePower(), span: t.span }; }
    return e;
  }
  parsePower() {
    const e = this.parseUnary();
    if (this.check('**')) {
      const t = this.adv();
      return { kind: 'Bin', op: '**', lhs: e, rhs: this.parsePower(), span: t.span };
    }
    return e;
  }
  parseUnary() {
    if (this.check('-') || this.check('!')) {
      const t = this.adv();
      return { kind: 'Unary', op: t.type, expr: this.parseUnary(), span: t.span };
    }
    return this.parsePostfix();
  }
  parsePostfix() {
    let e = this.parsePrimary();
    while (true) {
      if (this.check('(')) {
        const sp = this.adv().span;
        const args = [];
        if (!this.check(')')) {
          do {
            args.push(this.parseExpr());
            if (this.check(',')) this.adv(); else break;
          } while (true);
        }
        this.expect(')');
        e = { kind: 'Call', callee: e, args, span: sp };
      } else if (this.check('.')) {
        const sp = this.adv().span;
        const tok = this.adv();
        const field = (tok.type === 'IDENT' || (tok.value && /^[A-Za-z_][A-Za-z0-9_]*$/.test(tok.value)))
          ? tok.value
          : (() => {
              throw new LxDiagnostic('SyntaxError', `expected member name, got '${tok.value || tok.type}'`, this.fileLabel, tok.span.line, tok.span.col, String(tok.value || ' ').length);
            })();
        e = { kind: 'Member', obj: e, field, span: sp };
      } else if (this.check('[')) {
        const sp = this.adv().span;
        const index = this.parseExpr();
        this.expect(']');
        e = { kind: 'Index', obj: e, index, span: sp };
      } else break;
    }
    return e;
  }
  parsePrimary() {
    const t = this.adv();
    if (t.type === 'INT' || t.type === 'FLOAT' || t.type === 'STR') return { kind: 'Lit', value: t.value, span: t.span };
    if (t.type === 'TRUE') return { kind: 'Lit', value: true, span: t.span };
    if (t.type === 'FALSE') return { kind: 'Lit', value: false, span: t.span };
    if (t.type === 'NULL') return { kind: 'Lit', value: null, span: t.span };
    if (t.type === 'THIS') return { kind: 'This', span: t.span };
    if (t.type === 'IDENT') return { kind: 'Ident', name: t.value, span: t.span };
    if (t.type === 'NEW') {
      const className = this.expectIdent('class name');
      this.expect('(');
      const args = [];
      if (!this.check(')')) {
        do {
          args.push(this.parseExpr());
          if (this.check(',')) this.adv(); else break;
        } while (true);
      }
      this.expect(')');
      return { kind: 'New', className, args, span: t.span };
    }
    if (t.type === '[') {
      const items = [];
      if (!this.check(']')) {
        do {
          items.push(this.parseExpr());
          if (this.check(',')) this.adv(); else break;
        } while (true);
      }
      this.expect(']');
      return { kind: 'ArrayLit', items, span: t.span };
    }
    if (t.type === '{') {
      const entries = [];
      if (!this.check('}')) {
        do {
          const k = this.parseExpr();
          this.expect(':');
          const v = this.parseExpr();
          entries.push([k, v]);
          if (this.check(',')) this.adv(); else break;
        } while (true);
      }
      this.expect('}');
      return { kind: 'MapLit', entries, span: t.span };
    }
    if (t.type === '(') {
      const expr = this.parseExpr();
      this.expect(')');
      return expr;
    }
    throw new LxDiagnostic(
      'SyntaxError',
      `unexpected token '${t.value || t.type}'`,
      this.fileLabel,
      t.span.line,
      t.span.col,
      String(t.value || ' ').length
    );
  }
}

// ---- 3. Direct Lityx VM + Package Enforcement + Diagnostics ----
class ReturnSignal { constructor(v) { this.value = v; } }
class BreakSignal {}
class ContinueSignal {}
class ThrowSignal { constructor(msg) { this.msg = msg; } }

class LityxVM {
  constructor(stdoutFn = (s) => process.stdout.write(s + '\n')) {
    this.functions = new Map();
    this.classes = new Map();
    this.enums = new Map();
    this.gcCollections = 0;
    this.gcFreed = 0;
    this.gcPeakBytes = 0;
    this.gcThreshold = 4 * 1024 * 1024;
    this.gcPaused = false;
    this.gcLastPauseUs = 0;
    this.heapObjects = new Set();
    this.visitedFiles = new Set();
    this.sources = new Map();
    this.currentFile = '<input>';
    this.entryFile = '';
    this.stdout = stdoutFn;
  }

  trackObj(val) {
    if (val !== null && typeof val === 'object') {
      this.heapObjects.add(new WeakRef(val));
    }
    return val;
  }

  liveCount() {
    let n = 0;
    for (const ref of this.heapObjects) {
      if (ref.deref() !== undefined) n++;
      else {
        this.heapObjects.delete(ref);
        this.gcFreed++;
      }
    }
    const bytes = n * 64;
    if (bytes > this.gcPeakBytes) this.gcPeakBytes = bytes;
    return n;
  }

  gcCollectNow() {
    const t0 = process.hrtime.bigint();
    if (typeof global.gc === 'function') global.gc();
    const live = this.liveCount();
    this.gcCollections++;
    this.gcLastPauseUs = Number((process.hrtime.bigint() - t0) / 1000n);
    return live;
  }

  gcReport() {
    const live = this.liveCount();
    const bytes = live * 64;
    return `[Lityx GC] live=${live} bytes=${bytes} peak=${this.gcPeakBytes} threshold=${this.gcThreshold} collections=${this.gcCollections} freed=${this.gcFreed} pause_us=${this.gcLastPauseUs} paused=${this.gcPaused ? 'true' : 'false'}`;
  }

  formatVal(v) {
    if (v === null || v === undefined) return 'null';
    if (Array.isArray(v)) return '[' + v.map((x) => this.formatVal(x)).join(', ') + ']';
    if (v instanceof Map) {
      const parts = [];
      for (const [k, val] of v.entries()) parts.push(`${k}: ${this.formatVal(val)}`);
      return '{' + parts.join(', ') + '}';
    }
    if (typeof v === 'object' && v.__lxClass) return `<${v.__lxClass}>`;
    return String(v);
  }

  validatePackage(prog, filePath) {
    const stem = path.basename(filePath, path.extname(filePath));
    if (!prog.pkg || prog.pkg.length === 0) {
      throw new LxDiagnostic(
        'PackageError',
        `missing package declaration in '${stem}.lx'`,
        filePath,
        1,
        1,
        1,
        `Every .lx class must start with 'package ${stem};' (or 'package ... .${stem};').`
      );
    }
    const last = prog.pkg[prog.pkg.length - 1];
    if (last !== stem) {
      throw new LxDiagnostic(
        'PackageError',
        `package name '${last}' does not match file name '${stem}.lx'`,
        filePath,
        prog.pkgSpan.line,
        prog.pkgSpan.col,
        last.length,
        `Change the package declaration to 'package ${stem};' to match '${stem}.lx'.`
      );
    }
  }

  stdlibModules() {
    const vm = this;
    let rngState = null;
    const randFloat = () => {
      if (rngState === null) return Math.random();
      rngState = (rngState + 0x6D2B79F5) | 0;
      let t = Math.imul(rngState ^ (rngState >>> 15), 1 | rngState);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const jsToLx = (val) => {
      if (val === null || val === undefined || typeof val !== 'object') return val ?? null;
      if (Array.isArray(val)) return vm.trackObj(val.map((x) => jsToLx(x)));
      const m = new Map();
      for (const [k, v] of Object.entries(val)) m.set(k, jsToLx(v));
      return vm.trackObj(m);
    };
    const lxToJs = (val) => {
      if (val === null || val === undefined) return null;
      if (Array.isArray(val)) return val.map((x) => lxToJs(x));
      if (val instanceof Map) {
        const obj = {};
        for (const [k, v] of val.entries()) obj[String(k)] = lxToJs(v);
        return obj;
      }
      if (typeof val === 'object' && val.__lxClass) return `<${val.__lxClass}>`;
      return val;
    };

    const g = {
      width: 640,
      height: 480,
      title: 'Lityx Game',
      rgb: Buffer.alloc(640 * 480 * 3),
      initialized: false,
      open: false,
      headless: false,
      cursorVisible: true,
      targetFps: 0,
      frameCount: 0,
      triCount: 0,
      mouseX: 0,
      mouseY: 0,
      mouseDx: 0,
      mouseDy: 0,
      mouseWheel: 0,
      mouseLeft: false,
      mouseRight: false,
      mouseMiddle: false,
      lastDelta: 0.016,
      currentFps: 60.0,
      startTp: process.hrtime.bigint(),
      lastTp: process.hrtime.bigint(),
      mockKeys: new Map(),
      prevMockKeys: new Map(),
      camX: 0, camY: 1.8, camZ: 6, camYaw: 0, camPitch: 0, camRoll: 0, camFov: 70,
      nearClip: 0.1, farClip: 250, backfaceCull: true, wireframe: false,
      skyTop: [12, 18, 42], skyBot: [34, 52, 88],
      meshes: [],
    };
    const putPx = (x, y, r, gr, b) => {
      const ix = Math.trunc(x), iy = Math.trunc(y);
      if (!g.initialized || ix < 0 || iy < 0 || ix >= g.width || iy >= g.height) return;
      const idx = (iy * g.width + ix) * 3;
      g.rgb[idx] = Math.max(0, Math.min(255, Math.trunc(r)));
      g.rgb[idx + 1] = Math.max(0, Math.min(255, Math.trunc(gr)));
      g.rgb[idx + 2] = Math.max(0, Math.min(255, Math.trunc(b)));
    };
    const blendPx = (x, y, r, gr, b, a) => {
      const ix = Math.trunc(x), iy = Math.trunc(y), ia = Math.trunc(a);
      if (!g.initialized || ix < 0 || iy < 0 || ix >= g.width || iy >= g.height || ia <= 0) return;
      if (ia >= 255) { putPx(ix, iy, r, gr, b); return; }
      const idx = (iy * g.width + ix) * 3;
      const cr = Math.max(0, Math.min(255, Math.trunc(r)));
      const cg = Math.max(0, Math.min(255, Math.trunc(gr)));
      const cb = Math.max(0, Math.min(255, Math.trunc(b)));
      const al = Math.min(255, ia), inv = 255 - al;
      g.rgb[idx] = Math.trunc((cr * al + g.rgb[idx] * inv) / 255);
      g.rgb[idx + 1] = Math.trunc((cg * al + g.rgb[idx + 1] * inv) / 255);
      g.rgb[idx + 2] = Math.trunc((cb * al + g.rgb[idx + 2] * inv) / 255);
    };
    const GLYPHS = {
      '0': [0x3E, 0x51, 0x49, 0x45, 0x3E], '1': [0x00, 0x42, 0x7F, 0x40, 0x00],
      '2': [0x42, 0x61, 0x51, 0x49, 0x46], '3': [0x21, 0x41, 0x45, 0x4B, 0x31],
      '4': [0x18, 0x14, 0x12, 0x7F, 0x10], '5': [0x27, 0x45, 0x45, 0x45, 0x39],
      '6': [0x3C, 0x4A, 0x49, 0x49, 0x30], '7': [0x01, 0x71, 0x09, 0x05, 0x03],
      '8': [0x36, 0x49, 0x49, 0x49, 0x36], '9': [0x06, 0x49, 0x49, 0x29, 0x1E],
      A: [0x7E, 0x11, 0x11, 0x11, 0x7E], B: [0x7F, 0x49, 0x49, 0x49, 0x36],
      C: [0x3E, 0x41, 0x41, 0x41, 0x22], D: [0x7F, 0x41, 0x41, 0x22, 0x1C],
      E: [0x7F, 0x49, 0x49, 0x49, 0x41], F: [0x7F, 0x09, 0x09, 0x09, 0x01],
      G: [0x3E, 0x41, 0x49, 0x49, 0x7A], H: [0x7F, 0x08, 0x08, 0x08, 0x7F],
      I: [0x00, 0x41, 0x7F, 0x41, 0x00], J: [0x20, 0x40, 0x41, 0x3F, 0x01],
      K: [0x7F, 0x08, 0x14, 0x22, 0x41], L: [0x7F, 0x40, 0x40, 0x40, 0x40],
      M: [0x7F, 0x02, 0x0C, 0x02, 0x7F], N: [0x7F, 0x04, 0x08, 0x10, 0x7F],
      O: [0x3E, 0x41, 0x41, 0x41, 0x3E], P: [0x7F, 0x09, 0x09, 0x09, 0x06],
      Q: [0x3E, 0x41, 0x51, 0x21, 0x5E], R: [0x7F, 0x09, 0x19, 0x29, 0x46],
      S: [0x46, 0x49, 0x49, 0x49, 0x31], T: [0x01, 0x01, 0x7F, 0x01, 0x01],
      U: [0x3F, 0x40, 0x40, 0x40, 0x3F], V: [0x1F, 0x20, 0x40, 0x20, 0x1F],
      W: [0x3F, 0x40, 0x38, 0x40, 0x3F], X: [0x63, 0x14, 0x08, 0x14, 0x63],
      Y: [0x07, 0x08, 0x70, 0x08, 0x07], Z: [0x61, 0x51, 0x49, 0x45, 0x43],
      ':': [0x00, 0x36, 0x36, 0x00, 0x00], '-': [0x08, 0x08, 0x08, 0x08, 0x08],
      '+': [0x08, 0x08, 0x3E, 0x08, 0x08], '!': [0x00, 0x00, 0x5F, 0x00, 0x00],
      '.': [0x00, 0x60, 0x60, 0x00, 0x00], ',': [0x00, 0x50, 0x30, 0x00, 0x00],
      '/': [0x20, 0x10, 0x08, 0x04, 0x02], '|': [0x00, 0x00, 0x7F, 0x00, 0x00],
      '[': [0x00, 0x7F, 0x41, 0x41, 0x00], ']': [0x00, 0x41, 0x41, 0x7F, 0x00],
      '(': [0x00, 0x1C, 0x22, 0x41, 0x00], ')': [0x00, 0x41, 0x22, 0x1C, 0x00],
      '%': [0x23, 0x13, 0x08, 0x64, 0x62], '?': [0x02, 0x01, 0x51, 0x09, 0x06],
      '_': [0x40, 0x40, 0x40, 0x40, 0x40], '*': [0x14, 0x08, 0x3E, 0x08, 0x14],
      'Ç': [0x1C, 0x22, 0x62, 0x22, 0x14], 'ç': [0x1C, 0x22, 0x62, 0x22, 0x14],
      'Ğ': [0x38, 0x45, 0x56, 0x55, 0x78], 'ğ': [0x38, 0x45, 0x56, 0x55, 0x78],
      'İ': [0x00, 0x44, 0x7D, 0x44, 0x00], 'ı': [0x00, 0x44, 0x7C, 0x40, 0x00],
      'Ö': [0x38, 0x45, 0x44, 0x45, 0x38], 'ö': [0x38, 0x45, 0x44, 0x45, 0x38],
      'Ş': [0x24, 0x6A, 0x2A, 0x2A, 0x12], 'ş': [0x24, 0x6A, 0x2A, 0x2A, 0x12],
      'Ü': [0x3C, 0x41, 0x40, 0x41, 0x3C], 'ü': [0x3C, 0x41, 0x40, 0x41, 0x3C],
      '°': [0x00, 0x06, 0x09, 0x06, 0x00], '•': [0x00, 0x1C, 0x1C, 0x1C, 0x00],
      '→': [0x08, 0x08, 0x2A, 0x1C, 0x08], '←': [0x08, 0x1C, 0x2A, 0x08, 0x08],
      '↑': [0x04, 0x02, 0x7F, 0x02, 0x04], '↓': [0x10, 0x20, 0x7F, 0x20, 0x10],
      ';': [0x00, 0x56, 0x36, 0x00, 0x00], '=': [0x14, 0x14, 0x14, 0x14, 0x14],
      '#': [0x14, 0x7F, 0x14, 0x7F, 0x14], '@': [0x32, 0x49, 0x79, 0x41, 0x3E],
    };

    const httpRequestSync = (method, urlStr, bodyStr = '', headersObj = null) => {
      const worker = `
        const http = require('http');
        const https = require('https');
        const reqData = JSON.parse(require('fs').readFileSync(0, 'utf8'));
        const u = new URL(reqData.url);
        const mod = u.protocol === 'https:' ? https : http;
        const hdrs = Object.assign({ 'User-Agent': 'Lityx/1.0' }, reqData.headers || {});
        if (reqData.body) {
          if (!hdrs['Content-Type'] && !hdrs['content-type']) hdrs['Content-Type'] = 'application/json';
          hdrs['Content-Length'] = Buffer.byteLength(reqData.body);
        }
        const req = mod.request(u, { method: reqData.method, headers: hdrs }, (res) => {
          const chunks = [];
          res.on('data', (c) => chunks.push(c));
          res.on('end', () => {
            process.stdout.write(JSON.stringify({
              status: res.statusCode || 0,
              ok: (res.statusCode || 0) >= 200 && (res.statusCode || 0) < 400,
              body: Buffer.concat(chunks).toString('utf8'),
              headers: res.headers || {}
            }));
          });
        });
        req.on('error', (err) => {
          process.stdout.write(JSON.stringify({ status: 0, ok: false, body: err.message, headers: {} }));
        });
        if (reqData.body) req.write(reqData.body);
        req.end();
      `;
      let parsed;
      try {
        const raw = execFileSync(process.execPath, ['-e', worker], {
          env: { ...process.env, ELECTRON_RUN_AS_NODE: '1' },
          input: JSON.stringify({ method: String(method), url: String(urlStr), body: String(bodyStr || ''), headers: headersObj || {} }),
          encoding: 'utf8',
          timeout: 15000,
        });
        parsed = JSON.parse(raw);
      } catch (e) {
        parsed = { status: 0, ok: false, body: String(e.message || 'HTTP request failed'), headers: {} };
      }
      const hdrMap = new Map();
      if (parsed.headers && typeof parsed.headers === 'object') {
        for (const [k, v] of Object.entries(parsed.headers)) hdrMap.set(k.toLowerCase(), String(v));
      }
      return vm.trackObj(new Map([
        ['status', parsed.status],
        ['ok', Boolean(parsed.ok)],
        ['body', String(parsed.body || '')],
        ['headers', vm.trackObj(hdrMap)],
      ]));
    };

    const resolveLxPath = (rawPath) => {
      const p = String(rawPath ?? '');
      if (!p || path.isAbsolute(p)) return p;
      const tryDirs = [];
      if (vm.entryFile && vm.entryFile !== '<input>') {
        tryDirs.push(path.dirname(path.resolve(vm.entryFile)));
      }
      if (vm.currentFile && vm.currentFile !== '<input>') {
        const cd = path.dirname(path.resolve(vm.currentFile));
        if (!tryDirs.includes(cd)) tryDirs.push(cd);
      }
      for (const dir of tryDirs) {
        const cand = path.join(dir, p);
        if (fs.existsSync(cand)) return cand;
      }
      return p;
    };

    const splitFileLines = (text) => {
      if (!text) return [];
      const raw = text.split('\n');
      if (raw.length > 0 && raw[raw.length - 1] === '') raw.pop();
      return raw.map((line) => (line.endsWith('\r') ? line.slice(0, -1) : line));
    };

    const countNonOverlapping = (haystack, needle) => {
      if (!needle) return 0;
      let count = 0;
      let pos = 0;
      while (true) {
        const idx = haystack.indexOf(needle, pos);
        if (idx === -1) break;
        count++;
        pos = idx + needle.length;
      }
      return count;
    };

    const runFileSearch = (rawPath, rawTerms, caseSensitive = true) => {
      const reqPath = String(rawPath ?? '');
      const resolved = resolveLxPath(reqPath);
      const termList = Array.isArray(rawTerms)
        ? rawTerms.map((t) => String(t))
        : (rawTerms !== undefined && rawTerms !== null ? [String(rawTerms)] : []);
      if (!resolved || !fs.existsSync(resolved)) {
        return vm.trackObj(new Map([
          ['path', reqPath],
          ['resolved_path', resolved],
          ['found', false],
          ['total_lines', 0],
          ['total_matches', 0],
          ['results', vm.trackObj([])],
        ]));
      }
      const content = fs.readFileSync(resolved, 'utf8');
      const lines = splitFileLines(content);
      const normLines = caseSensitive ? lines : lines.map((l) => trLower(l));
      let totalMatches = 0;
      const results = [];
      for (const term of termList) {
        const needle = caseSensitive ? term : trLower(term);
        let termCount = 0;
        const matchedLines = [];
        const lineCounts = new Map();
        if (needle.length > 0) {
          for (let i = 0; i < normLines.length; i++) {
            const c = countNonOverlapping(normLines[i], needle);
            if (c > 0) {
              const ln = i + 1;
              termCount += c;
              matchedLines.push(ln);
              lineCounts.set(String(ln), c);
            }
          }
        }
        totalMatches += termCount;
        results.push(vm.trackObj(new Map([
          ['term', term],
          ['count', termCount],
          ['lines', vm.trackObj(matchedLines)],
          ['line_counts', vm.trackObj(lineCounts)],
        ])));
      }
      return vm.trackObj(new Map([
        ['path', reqPath],
        ['resolved_path', resolved],
        ['found', true],
        ['total_lines', lines.length],
        ['total_matches', totalMatches],
        ['results', vm.trackObj(results)],
      ]));
    };

    const ioMod = {
      read_file: (p) => {
        const rp = resolveLxPath(p);
        return rp && fs.existsSync(rp) ? fs.readFileSync(rp, 'utf8') : '';
      },
      read_lines: (p) => {
        const rp = resolveLxPath(p);
        if (!rp || !fs.existsSync(rp)) return vm.trackObj([]);
        return vm.trackObj(splitFileLines(fs.readFileSync(rp, 'utf8')));
      },
      write_file: (p, c) => { fs.writeFileSync(String(p), String(c), 'utf8'); return true; },
      exists: (p) => {
        const rp = resolveLxPath(p);
        return Boolean(rp) && fs.existsSync(rp);
      },
      search: (p, terms, caseSensitive = true) => runFileSearch(p, terms, Boolean(caseSensitive)),
      search_report: (p, terms, caseSensitive = true) => {
        const res = runFileSearch(p, terms, Boolean(caseSensitive));
        if (!res.get('found')) {
          vm.stdout(`Dosya bulunamadı: ${res.get('path')}`);
          return res;
        }
        vm.stdout(`=== Dosya Tarama Raporu: ${res.get('path')} (${res.get('total_lines')} satır) ===`);
        for (const item of res.get('results')) {
          const term = item.get('term');
          const count = item.get('count');
          const lines = item.get('lines');
          if (count > 0) {
            vm.stdout(`'${term}': ${count} adet | Satırlar: ${lines.join(', ')}`);
          } else {
            vm.stdout(`'${term}': 0 adet | Bulunamadı`);
          }
        }
        vm.stdout(`Toplam eşleşme: ${res.get('total_matches')}`);
        return res;
      },
      input: (prompt = '') => {
        if (prompt) process.stdout.write(String(prompt));
        const buf = Buffer.alloc(4096);
        const n = fs.readSync(0, buf, 0, 4096, null);
        return buf.toString('utf8', 0, n).replace(/[\r\n]+$/, '');
      },
    };

    const httpMod = {
      request: (method, url, body = '', headers = null) =>
        httpRequestSync(method, url, body, headers ? lxToJs(headers) : {}),
      get: (url) => httpRequestSync('GET', url, '', {}),
      post: (url, body = '', contentType = 'application/json') =>
        httpRequestSync('POST', url, body, contentType ? { 'Content-Type': String(contentType) } : {}),
      download: (url, dest) => {
        const res = httpRequestSync('GET', url, '', {});
        if (!res.get('ok')) return false;
        fs.writeFileSync(String(dest), String(res.get('body')), 'utf8');
        return true;
      },
      serve_once: (port, status, body, contentType = 'text/plain') => {
        const worker = `
          const http = require('http');
          const cfg = JSON.parse(require('fs').readFileSync(0, 'utf8'));
          const srv = http.createServer((req, res) => {
            res.writeHead(cfg.status, { 'Content-Type': cfg.ct, 'Content-Length': Buffer.byteLength(cfg.body) });
            res.end(cfg.body, () => srv.close());
          });
          srv.listen(cfg.port, '127.0.0.1');
        `;
        try {
          execFileSync(process.execPath, ['-e', worker], {
            env: { ...process.env, ELECTRON_RUN_AS_NODE: '1' },
            input: JSON.stringify({ port: Number(port), status: Number(status), body: String(body), ct: String(contentType || 'text/plain') }),
            encoding: 'utf8',
            timeout: 15000,
          });
          return true;
        } catch {
          return false;
        }
      },
      url_encode: (s) => encodeURIComponent(String(s)),
      url_decode: (s) => decodeURIComponent(String(s).replace(/\+/g, ' ')),
    };

    const intGcd = (a, b) => {
      let x = Math.abs(Math.trunc(Number(a) || 0));
      let y = Math.abs(Math.trunc(Number(b) || 0));
      while (y !== 0) {
        const t = x % y;
        x = y;
        y = t;
      }
      return x;
    };

    const intLcm = (a, b) => {
      const x = Math.abs(Math.trunc(Number(a) || 0));
      const y = Math.abs(Math.trunc(Number(b) || 0));
      if (x === 0 || y === 0) return 0;
      return Math.trunc(x / intGcd(x, y)) * y;
    };

    const makeFracObj = (num, den) => {
      let n = Math.trunc(Number(num));
      let d = Math.trunc(Number(den));
      if (!Number.isFinite(n) || !Number.isFinite(d)) {
        throw new ThrowSignal('ValueError: invalid fraction operands');
      }
      if (d === 0) throw new ThrowSignal('Division by zero');
      if (d < 0) { n = -n; d = -d; }
      if (n === 0) {
        return vm.trackObj(new Map([['num', 0], ['den', 1], ['str', '0'], ['value', 0]]));
      }
      const g = intGcd(n, d);
      n = Math.trunc(n / g);
      d = Math.trunc(d / g);
      const s = d === 1 ? String(n) : `${n}/${d}`;
      return vm.trackObj(new Map([['num', n], ['den', d], ['str', s], ['value', n / d]]));
    };

    const parseFrac = (v, denOpt) => {
      if (denOpt !== undefined) return makeFracObj(v, denOpt);
      if (v instanceof Map && v.has('num') && v.has('den')) {
        return makeFracObj(v.get('num'), v.get('den'));
      }
      if (typeof v === 'string') {
        const trimmed = v.trim();
        if (!trimmed) throw new ThrowSignal('ValueError: empty fraction string');
        const parts = trimmed.split('/');
        if (parts.length === 1) {
          if (!/^[+-]?\d+$/.test(parts[0].trim())) {
            throw new ThrowSignal(`ValueError: invalid fraction '${v}'`);
          }
          return makeFracObj(Number(parts[0].trim()), 1);
        }
        if (parts.length === 2) {
          const ns = parts[0].trim();
          const ds = parts[1].trim();
          if (!/^[+-]?\d+$/.test(ns) || !/^[+-]?\d+$/.test(ds)) {
            throw new ThrowSignal(`ValueError: invalid fraction '${v}'`);
          }
          return makeFracObj(Number(ns), Number(ds));
        }
        throw new ThrowSignal(`ValueError: invalid fraction '${v}'`);
      }
      if (typeof v === 'number' && Number.isFinite(v)) {
        if (Number.isInteger(v)) return makeFracObj(v, 1);
        throw new ThrowSignal('ValueError: use math.frac_from_float() for floating-point numbers');
      }
      throw new ThrowSignal('ValueError: invalid fraction input');
    };

    const readNumList = (arr, fnName) => {
      if (!Array.isArray(arr)) throw new ThrowSignal(`TypeError: math.${fnName}() expects a list`);
      return arr.map((x) => Number(x));
    };

    return {
      math: {
        PI: Math.PI,
        E: Math.E,
        add: (a, b) => a + b,
        sub: (a, b) => a - b,
        mul: (a, b) => a * b,
        div: (a, b) => { if (b === 0) throw new ThrowSignal('Division by zero'); return Number.isInteger(a) && Number.isInteger(b) ? Math.trunc(a / b) : a / b; },
        mod: (a, b) => { if (b === 0) throw new ThrowSignal('Modulo by zero'); return a % b; },
        fadd: (a, b) => a + b,
        fsub: (a, b) => a - b,
        fmul: (a, b) => a * b,
        fdiv: (a, b) => a / b,
        pow: (a, b) => Math.pow(a, b),
        sqrt: (x) => Math.sqrt(x),
        cbrt: (x) => Math.cbrt(x),
        abs: (x) => Math.abs(x),
        fabs: (x) => Math.abs(x),
        sign: (x) => (x > 0 ? 1 : x < 0 ? -1 : 0),
        min: (a, b) => Math.min(a, b),
        max: (a, b) => Math.max(a, b),
        clamp: (x, lo, hi) => Math.min(Math.max(x, lo), hi),
        sin: (x) => Math.sin(x),
        cos: (x) => Math.cos(x),
        tan: (x) => Math.tan(x),
        log: (x) => Math.log(x),
        log10: (x) => Math.log10(x),
        log2: (x) => Math.log2(x),
        exp: (x) => Math.exp(x),
        deg: (r) => (r * 180) / Math.PI,
        rad: (d) => (d * Math.PI) / 180,
        floor: (x) => Math.floor(x),
        ceil: (x) => Math.ceil(x),
        round: (x) => Math.round(x),
        hypot: (x, y) => Math.hypot(x, y),
        gcd: (a, b) => intGcd(a, b),
        lcm: (a, b) => intLcm(a, b),
        factorial: (n) => {
          const k = Math.trunc(Number(n));
          if (k < 0 || k > 20) throw new ThrowSignal('ValueError: factorial argument must be between 0 and 20');
          let r = 1;
          for (let i = 2; i <= k; i++) r *= i;
          return r;
        },
        perm: (n, k) => {
          const nn = Math.trunc(Number(n));
          const kk = Math.trunc(Number(k));
          if (nn < 0) throw new ThrowSignal('ValueError: perm argument n must be >= 0');
          if (kk < 0 || kk > nn) return 0;
          let r = 1;
          for (let i = 0; i < kk; i++) r *= (nn - i);
          return r;
        },
        comb: (n, k) => {
          const nn = Math.trunc(Number(n));
          let kk = Math.trunc(Number(k));
          if (nn < 0) throw new ThrowSignal('ValueError: comb argument n must be >= 0');
          if (kk < 0 || kk > nn) return 0;
          if (kk > nn - kk) kk = nn - kk;
          let num = 1;
          let den = 1;
          for (let i = 1; i <= kk; i++) {
            num *= (nn - kk + i);
            den *= i;
            const g = intGcd(num, den);
            num = Math.trunc(num / g);
            den = Math.trunc(den / g);
          }
          return Math.trunc(num / den);
        },
        is_prime: (n) => {
          const k = Math.trunc(Number(n));
          if (k < 2) return false;
          if (k === 2 || k === 3) return true;
          if (k % 2 === 0 || k % 3 === 0) return false;
          for (let i = 5; i * i <= k; i += 6) {
            if (k % i === 0 || k % (i + 2) === 0) return false;
          }
          return true;
        },
        sum: (arr) => readNumList(arr, 'sum').reduce((acc, x) => acc + x, 0),
        mean: (arr) => {
          const vals = readNumList(arr, 'mean');
          if (vals.length === 0) throw new ThrowSignal('ValueError: mean() of empty list');
          return vals.reduce((acc, x) => acc + x, 0) / vals.length;
        },
        median: (arr) => {
          const vals = readNumList(arr, 'median');
          if (vals.length === 0) throw new ThrowSignal('ValueError: median() of empty list');
          vals.sort((a, b) => a - b);
          const mid = Math.trunc(vals.length / 2);
          return vals.length % 2 === 1 ? vals[mid] : (vals[mid - 1] + vals[mid]) / 2;
        },
        frac: (a, b) => parseFrac(a, b),
        frac_simplify: (a, b) => parseFrac(a, b),
        frac_add: (a, b) => {
          const f1 = parseFrac(a);
          const f2 = parseFrac(b);
          return makeFracObj(f1.get('num') * f2.get('den') + f2.get('num') * f1.get('den'), f1.get('den') * f2.get('den'));
        },
        frac_sub: (a, b) => {
          const f1 = parseFrac(a);
          const f2 = parseFrac(b);
          return makeFracObj(f1.get('num') * f2.get('den') - f2.get('num') * f1.get('den'), f1.get('den') * f2.get('den'));
        },
        frac_mul: (a, b) => {
          const f1 = parseFrac(a);
          const f2 = parseFrac(b);
          return makeFracObj(f1.get('num') * f2.get('num'), f1.get('den') * f2.get('den'));
        },
        frac_div: (a, b) => {
          const f1 = parseFrac(a);
          const f2 = parseFrac(b);
          if (f2.get('num') === 0) throw new ThrowSignal('Division by zero');
          return makeFracObj(f1.get('num') * f2.get('den'), f1.get('den') * f2.get('num'));
        },
        frac_eq: (a, b) => {
          const f1 = parseFrac(a);
          const f2 = parseFrac(b);
          return f1.get('num') === f2.get('num') && f1.get('den') === f2.get('den');
        },
        frac_cmp: (a, b) => {
          const f1 = parseFrac(a);
          const f2 = parseFrac(b);
          const lhs = f1.get('num') * f2.get('den');
          const rhs = f2.get('num') * f1.get('den');
          return lhs < rhs ? -1 : lhs > rhs ? 1 : 0;
        },
        frac_to_float: (a) => parseFrac(a).get('value'),
        frac_to_str: (a) => parseFrac(a).get('str'),
        frac_from_float: (x, maxDen = 10000) => {
          let val = Number(x);
          const md = Math.max(1, Math.trunc(Number(maxDen) || 10000));
          if (!Number.isFinite(val)) throw new ThrowSignal('ValueError: cannot convert non-finite float to fraction');
          const neg = val < 0;
          val = Math.abs(val);
          let h1 = 1, h2 = 0, k1 = 0, k2 = 1;
          let b = val;
          for (let i = 0; i < 64; i++) {
            const a = Math.floor(b);
            const h = a * h1 + h2;
            const k = a * k1 + k2;
            if (k > md) break;
            h2 = h1; h1 = h;
            k2 = k1; k1 = k;
            const rem = b - a;
            if (rem < 1e-12) break;
            b = 1 / rem;
          }
          return makeFracObj(neg ? -h1 : h1, k1);
        },
        rand: () => Math.random(),
        rand_int: (lo, hi) => Math.floor(Math.random() * (hi - lo + 1)) + lo,
      },
      io: ioMod,
      gc: {
        collect: () => { vm.gcCollectNow(); },
        stats: () => { vm.stdout(vm.gcReport()); },
        report: () => vm.gcReport(),
        live_count: () => vm.liveCount(),
        bytes: () => vm.liveCount() * 64,
        peak_bytes: () => { vm.liveCount(); return vm.gcPeakBytes; },
        total_freed: () => { vm.liveCount(); return vm.gcFreed; },
        collections: () => vm.gcCollections,
        pause: () => { vm.gcPaused = true; },
        resume: () => {
          vm.gcPaused = false;
          if (vm.liveCount() * 64 >= vm.gcThreshold) vm.gcCollectNow();
        },
        is_paused: () => vm.gcPaused,
        set_threshold: (bytes) => {
          const n = Math.trunc(Number(bytes) || 0);
          vm.gcThreshold = Math.max(64 * 1024, n);
        },
      },
      sys: {
        clock: () => Date.now(),
        sleep: (ms) => {
          const n = Math.max(0, Math.trunc(Number(ms) || 0));
          if (n > 0) Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, n);
        },
        exit: (code = 0) => process.exit(Number(code) || 0),
      },
      lai: (() => {
        const LAI_FAST_REV = '20.2.19-lai1';
        const findFastBin = () => {
          const name = process.platform === 'win32' ? 'lx-fast.exe' : 'lx-fast';
          const bundled = path.join(__dirname, name);
          if (fs.existsSync(bundled)) return bundled;
          const home = process.env.USERPROFILE || process.env.HOME || require('os').homedir();
          const lxHome = path.join(home, '.lityx');
          const homeBin = path.join(lxHome, 'bin', name);
          const revFile = path.join(lxHome, '.fast_rev');
          if (fs.existsSync(homeBin)) {
            if (fs.existsSync(revFile)) {
              const rev = fs.readFileSync(revFile, 'utf8').trim();
              if (rev === LAI_FAST_REV) return homeBin;
            }
          }
          return '';
        };
        const runFastSnippet = (buildCode) => {
          const { execFileSync } = require('child_process');
          const fast = findFastBin();
          if (!fast) throw new ThrowSignal("LAI1 engine requires up-to-date native lx-fast binary (run: lx setup, or check ~/.lityx/setup.log)");
          const stem = `_lai_${Date.now()}_${Math.floor(Math.random() * 1e6)}`;
          const tmpScript = path.join(require('os').tmpdir(), `${stem}.lx`);
          const code = typeof buildCode === 'function' ? buildCode(stem) : buildCode;
          fs.writeFileSync(tmpScript, code, 'utf8');
          try {
            return execFileSync(fast, ['run', tmpScript], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] }).trim();
          } finally {
            try { fs.unlinkSync(tmpScript); } catch (_) {}
          }
        };
        return {
          devices: () => {
            const fast = findFastBin();
            if (fast) {
              try {
                return runFastSnippet((s) => `package ${s};\nimport lai;\nprint(lai.devices());\n`);
              } catch (_) {}
            }
            return JSON.stringify([{ api: 'CPU', name: require('os').cpus()[0]?.model || 'CPU', compute_units: require('os').cpus().length, is_gpu: false }]);
          },
          hw: () => runFastSnippet((s) => `package ${s};\nimport lai;\nprint(lai.hw());\n`),
          packs: () => runFastSnippet((s) => `package ${s};\nimport lai;\nprint(lai.packs());\n`),
          train: (dataPath, outPath = 'model.lai') =>
            runFastSnippet((s) => `package ${s};\nimport lai;\nprint(lai.train(${JSON.stringify(String(dataPath))}, ${JSON.stringify(String(outPath))}));\n`),
          train_auto: (dataPath) =>
            runFastSnippet((s) => `package ${s};\nimport lai;\nprint(lai.train_auto(${JSON.stringify(String(dataPath))}));\n`),
          train_pro: (dataPath, outPath = 'model.lai', preset = 'auto', precision = 'f32', epochs = 0, systemPrompt = '', stdPacks = '', deepPacks = '') =>
            runFastSnippet((s) => `package ${s};\nimport lai;\nprint(lai.train_pro(${JSON.stringify(String(dataPath))}, ${JSON.stringify(String(outPath))}, ${JSON.stringify(String(preset))}, ${JSON.stringify(String(precision))}, ${Math.trunc(Number(epochs) || 0)}, ${JSON.stringify(String(systemPrompt))}, ${JSON.stringify(String(stdPacks))}, ${JSON.stringify(String(deepPacks))}));\n`),
          train_pack: (packsCsv, outPath = 'model.lai', deep = false, precision = 'f32', preset = 'auto') =>
            runFastSnippet((s) => `package ${s};\nimport lai;\nprint(lai.train_pack(${JSON.stringify(String(packsCsv))}, ${JSON.stringify(String(outPath))}, ${Boolean(deep)}, ${JSON.stringify(String(precision))}, ${JSON.stringify(String(preset))}));\n`),
          inspect: (laiPath) => {
            try {
              return runFastSnippet((s) => `package ${s};\nimport lai;\nprint(lai.inspect(${JSON.stringify(String(laiPath))}));\n`);
            } catch (e) {
              return JSON.stringify({ ok: false, error: String(e.message || e) });
            }
          },
          ask: (laiPath, prompt) =>
            runFastSnippet((s) => `package ${s};\nimport lai;\nprint(lai.ask(${JSON.stringify(String(laiPath))}, ${JSON.stringify(String(prompt))}));\n`),
          ask_deep: (laiPath, prompt, steps = 4) =>
            runFastSnippet((s) => `package ${s};\nimport lai;\nprint(lai.ask_deep(${JSON.stringify(String(laiPath))}, ${JSON.stringify(String(prompt))}, ${Math.trunc(Number(steps) || 4)}));\n`),
          test_ui: (laiPath = 'model.lai') => {
            const { spawnSync } = require('child_process');
            const fast = findFastBin();
            if (!fast) throw new ThrowSignal("LAI test UI requires up-to-date native lx-fast binary (run: lx setup)");
            spawnSync(fast, ['run', 'test', String(laiPath)], { stdio: 'inherit' });
          },
          runai: (laiPath = 'model.lai') => {
            const { spawnSync } = require('child_process');
            const fast = findFastBin();
            if (!fast) throw new ThrowSignal("LAI runai requires up-to-date native lx-fast binary (run: lx setup)");
            spawnSync(fast, ['runai', String(laiPath)], { stdio: 'inherit' });
          },
        };
      })(),
      random: {
        seed: (s) => { rngState = Math.trunc(Number(s) || 0); },
        int: (lo, hi) => {
          let a = Math.trunc(Number(lo) || 0), b = Math.trunc(Number(hi) || 100);
          if (b < a) [a, b] = [b, a];
          return Math.floor(randFloat() * (b - a + 1)) + a;
        },
        float: () => randFloat(),
        range: (lo, hi) => {
          let a = Number(lo) || 0, b = Number(hi) || 1;
          if (b < a) [a, b] = [b, a];
          return a + randFloat() * (b - a);
        },
        bool: () => randFloat() < 0.5,
        chance: (prob) => randFloat() < Number(prob),
        uuid: () => crypto.randomUUID(),
        choice: (arr) => (Array.isArray(arr) && arr.length > 0 ? arr[Math.floor(randFloat() * arr.length)] : null),
        shuffle: (arr) => {
          if (!Array.isArray(arr)) return arr;
          for (let i = arr.length - 1; i > 0; i--) {
            const j = Math.floor(randFloat() * (i + 1));
            [arr[i], arr[j]] = [arr[j], arr[i]];
          }
          return arr;
        },
      },
      time: {
        now: () => Date.now(),
        unix: () => Math.trunc(Date.now() / 1000),
        mono_ns: () => Number(process.hrtime.bigint()),
        mono_ms: () => Math.trunc(Number(process.hrtime.bigint()) / 1e6),
        sleep: (ms) => {
          const n = Math.max(0, Math.trunc(Number(ms) || 0));
          if (n > 0) Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, n);
        },
        iso: () => new Date().toISOString().replace(/\.\d{3}Z$/, 'Z'),
        format: (unixMs) => new Date(Number(unixMs) || 0).toISOString().slice(0, 19).replace('T', ' '),
      },
      os: {
        name: () => (process.platform === 'win32' ? 'windows' : process.platform === 'darwin' ? 'macos' : 'linux'),
        arch: () => (process.arch === 'x64' ? 'x86_64' : process.arch === 'ia32' ? 'x86' : process.arch),
        cpu_count: () => Math.max(1, (os.cpus() || []).length),
        memory_mb: () => Math.trunc(os.totalmem() / (1024 * 1024)),
        hostname: () => os.hostname(),
        user: () => process.env.USER || process.env.USERNAME || 'user',
        cwd: () => process.cwd(),
        env: (k) => process.env[String(k)] || '',
        set_env: (k, v) => { process.env[String(k)] = String(v ?? ''); return true; },
        pid: () => process.pid,
        read_file: ioMod.read_file,
        read_lines: ioMod.read_lines,
        write_file: ioMod.write_file,
        exists: ioMod.exists,
        search: ioMod.search,
        search_report: ioMod.search_report,
        append_file: (p, c) => { fs.appendFileSync(String(p), String(c), 'utf8'); return true; },
        is_dir: (p) => { try { return fs.statSync(String(p)).isDirectory(); } catch { return false; } },
        is_file: (p) => { try { return fs.statSync(String(p)).isFile(); } catch { return false; } },
        file_size: (p) => { try { return fs.statSync(String(p)).size; } catch { return -1; } },
        mkdir: (p) => { fs.mkdirSync(String(p), { recursive: true }); return true; },
        remove: (p) => { try { if (!fs.existsSync(String(p))) return false; fs.rmSync(String(p), { recursive: true, force: true }); return true; } catch { return false; } },
        list_dir: (p) => { try { return vm.trackObj(fs.readdirSync(String(p))); } catch { return vm.trackObj([]); } },
        exec: (cmd) => { try { return execSync(String(cmd), { encoding: 'utf8' }).replace(/[\r\n]+$/, ''); } catch { return ''; } },
        exec_code: (cmd) => { try { execSync(String(cmd), { stdio: 'ignore' }); return 0; } catch (e) { return typeof e.status === 'number' ? e.status : 1; } },
      },
      json: {
        parse: (text) => {
          try { return jsToLx(JSON.parse(String(text))); }
          catch (e) { throw new ThrowSignal(`JSONError: ${e.message}`); }
        },
        stringify: (val) => JSON.stringify(lxToJs(val)),
        pretty: (val) => JSON.stringify(lxToJs(val), null, 2),
        valid: (text) => { try { JSON.parse(String(text)); return true; } catch { return false; } },
      },
      http: httpMod,
      ligame: {
        set_headless: (h) => { g.headless = Boolean(h); },
        set_title: (t) => { g.title = String(t || 'Lityx 2D'); },
        set_cursor: (v) => { g.cursorVisible = Boolean(v); },
        limit_fps: (fps) => { const f = Math.trunc(Number(fps) || 0); g.targetFps = f > 0 ? Math.min(f, 240) : 0; },
        init: (title = 'Lityx Game', w = 640, h = 480) => {
          g.title = String(title);
          g.width = Math.max(1, Math.trunc(Number(w) || 640));
          g.height = Math.max(1, Math.trunc(Number(h) || 480));
          g.rgb = Buffer.alloc(g.width * g.height * 3);
          g.initialized = true;
          g.open = true;
          g.frameCount = 0;
          g.triCount = 0;
          g.prevMockKeys.clear();
          g.startTp = process.hrtime.bigint();
          g.lastTp = g.startTp;
          return true;
        },
        is_open: () => g.open,
        pixel: (x, y, r, gr, b) => putPx(x, y, r, gr, b),
        clear: (r = 0, gr = 0, b = 0) => {
          if (!g.initialized) return;
          const cr = Math.max(0, Math.min(255, Math.trunc(r)));
          const cg = Math.max(0, Math.min(255, Math.trunc(gr)));
          const cb = Math.max(0, Math.min(255, Math.trunc(b)));
          for (let i = 0; i < g.rgb.length; i += 3) {
            g.rgb[i] = cr; g.rgb[i + 1] = cg; g.rgb[i + 2] = cb;
          }
        },
        rect: (x, y, w, h, r, gr, b) => {
          const x0 = Math.trunc(x), y0 = Math.trunc(y), ww = Math.trunc(w), hh = Math.trunc(h);
          for (let py = y0; py < y0 + hh; py++)
            for (let px = x0; px < x0 + ww; px++) putPx(px, py, r, gr, b);
        },
        rect_alpha: (x, y, w, h, r, gr, b, a) => {
          const x0 = Math.trunc(x), y0 = Math.trunc(y), ww = Math.trunc(w), hh = Math.trunc(h);
          for (let py = y0; py < y0 + hh; py++)
            for (let px = x0; px < x0 + ww; px++) blendPx(px, py, r, gr, b, a);
        },
        rect_outline: (x, y, w, h, r, gr, b) => {
          const x0 = Math.trunc(x), y0 = Math.trunc(y), ww = Math.trunc(w), hh = Math.trunc(h);
          for (let px = x0; px < x0 + ww; px++) { putPx(px, y0, r, gr, b); putPx(px, y0 + hh - 1, r, gr, b); }
          for (let py = y0; py < y0 + hh; py++) { putPx(x0, py, r, gr, b); putPx(x0 + ww - 1, py, r, gr, b); }
        },
        rounded_rect: (x, y, w, h, rad, r, gr, b) => {
          const x0 = Math.trunc(x), y0 = Math.trunc(y), ww = Math.trunc(w), hh = Math.trunc(h);
          const rr = Math.max(0, Math.min(Math.trunc(rad), Math.trunc(Math.min(ww, hh) / 2)));
          for (let py = y0; py < y0 + hh; py++) {
            for (let px = x0; px < x0 + ww; px++) {
              let inside = true;
              if (rr > 0) {
                const cx = px < x0 + rr ? x0 + rr : (px >= x0 + ww - rr ? x0 + ww - rr - 1 : px);
                const cy = py < y0 + rr ? y0 + rr : (py >= y0 + hh - rr ? y0 + hh - rr - 1 : py);
                if (cx !== px && cy !== py) inside = (px - cx) * (px - cx) + (py - cy) * (py - cy) <= rr * rr;
              }
              if (inside) putPx(px, py, r, gr, b);
            }
          }
        },
        gradient_rect: (x, y, w, h, r1, g1, b1, r2, g2, b2, vert) => {
          const x0 = Math.trunc(x), y0 = Math.trunc(y), ww = Math.trunc(w), hh = Math.trunc(h);
          for (let py = 0; py < hh; py++) {
            for (let px = 0; px < ww; px++) {
              const t = vert ? (hh > 1 ? py / (hh - 1) : 0) : (ww > 1 ? px / (ww - 1) : 0);
              putPx(x0 + px, y0 + py, r1 + (r2 - r1) * t, g1 + (g2 - g1) * t, b1 + (b2 - b1) * t);
            }
          }
        },
        circle: (cx, cy, rad, r, gr, b) => {
          const icx = Math.trunc(cx), icy = Math.trunc(cy), ir = Math.trunc(rad);
          const r2 = ir * ir;
          for (let dy = -ir; dy <= ir; dy++)
            for (let dx = -ir; dx <= ir; dx++)
              if (dx * dx + dy * dy <= r2) putPx(icx + dx, icy + dy, r, gr, b);
        },
        circle_outline: (cx, cy, rad, r, gr, b) => {
          const icx = Math.trunc(cx), icy = Math.trunc(cy), ir = Math.trunc(rad);
          if (ir <= 0) { putPx(icx, icy, r, gr, b); return; }
          let x = ir, y = 0, err = 1 - ir;
          while (x >= y) {
            putPx(icx + x, icy + y, r, gr, b); putPx(icx + y, icy + x, r, gr, b);
            putPx(icx - y, icy + x, r, gr, b); putPx(icx - x, icy + y, r, gr, b);
            putPx(icx - x, icy - y, r, gr, b); putPx(icx - y, icy - x, r, gr, b);
            putPx(icx + y, icy - x, r, gr, b); putPx(icx + x, icy - y, r, gr, b);
            y++;
            if (err < 0) err += 2 * y + 1; else { x--; err += 2 * (y - x) + 1; }
          }
        },
        ellipse: (cx, cy, rx, ry, r, gr, b) => {
          const icx = Math.trunc(cx), icy = Math.trunc(cy), irx = Math.trunc(rx), iry = Math.trunc(ry);
          if (irx <= 0 || iry <= 0) return;
          for (let dy = -iry; dy <= iry; dy++)
            for (let dx = -irx; dx <= irx; dx++)
              if ((dx * dx) / (irx * irx) + (dy * dy) / (iry * iry) <= 1.0) putPx(icx + dx, icy + dy, r, gr, b);
        },
        triangle: (x1, y1, x2, y2, x3, y3, r, gr, b) => {
          if (!g.initialized) return;
          const ax = Math.trunc(x1), ay = Math.trunc(y1), bx = Math.trunc(x2), by = Math.trunc(y2), cx = Math.trunc(x3), cy = Math.trunc(y3);
          const minx = Math.max(0, Math.min(ax, bx, cx)), maxx = Math.min(g.width - 1, Math.max(ax, bx, cx));
          const miny = Math.max(0, Math.min(ay, by, cy)), maxy = Math.min(g.height - 1, Math.max(ay, by, cy));
          const area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
          if (Math.abs(area) < 1e-6) return;
          for (let py = miny; py <= maxy; py++)
            for (let px = minx; px <= maxx; px++) {
              const w0 = ((bx - px) * (cy - py) - (by - py) * (cx - px)) / area;
              const w1 = ((cx - px) * (ay - py) - (cy - py) * (ax - px)) / area;
              const w2 = 1 - w0 - w1;
              if (w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6) putPx(px, py, r, gr, b);
            }
        },
        line: (x1, y1, x2, y2, r, gr, b) => {
          let ax = Math.trunc(x1), ay = Math.trunc(y1);
          const bx = Math.trunc(x2), by = Math.trunc(y2);
          const dx = Math.abs(bx - ax), sx = ax < bx ? 1 : -1;
          const dy = -Math.abs(by - ay), sy = ay < by ? 1 : -1;
          let err = dx + dy;
          while (true) {
            putPx(ax, ay, r, gr, b);
            if (ax === bx && ay === by) break;
            const e2 = 2 * err;
            if (e2 >= dy) { err += dy; ax += sx; }
            if (e2 <= dx) { err += dx; ay += sy; }
          }
        },
        line_thick: (x1, y1, x2, y2, th, r, gr, b) => {
          let ax = Math.trunc(x1), ay = Math.trunc(y1);
          const bx = Math.trunc(x2), by = Math.trunc(y2);
          const rad = Math.max(0, Math.trunc((Math.trunc(th) - 1) / 2)), r2 = rad * rad;
          const dx = Math.abs(bx - ax), sx = ax < bx ? 1 : -1;
          const dy = -Math.abs(by - ay), sy = ay < by ? 1 : -1;
          let err = dx + dy;
          while (true) {
            for (let oy = -rad; oy <= rad; oy++)
              for (let ox = -rad; ox <= rad; ox++)
                if (ox * ox + oy * oy <= r2) putPx(ax + ox, ay + oy, r, gr, b);
            if (ax === bx && ay === by) break;
            const e2 = 2 * err;
            if (e2 >= dy) { err += dy; ax += sx; }
            if (e2 <= dx) { err += dx; ay += sy; }
          }
        },
        bar: (x, y, w, h, ratio, fgr, fgg, fgb, bgr, bgg, bgb) => {
          const x0 = Math.trunc(x), y0 = Math.trunc(y), ww = Math.trunc(w), hh = Math.trunc(h);
          if (ww <= 0 || hh <= 0) return;
          const t = Math.max(0, Math.min(1, Number(ratio) || 0));
          for (let py = y0; py < y0 + hh; py++)
            for (let px = x0; px < x0 + ww; px++) putPx(px, py, bgr, bgg, bgb);
          const fw = Math.round((ww - 2) * t);
          if (fw > 0 && hh > 2)
            for (let py = y0 + 1; py < y0 + hh - 1; py++)
              for (let px = x0 + 1; px < x0 + 1 + fw; px++) putPx(px, py, fgr, fgg, fgb);
        },
        panel: (x, y, w, h, bgr, bgg, bgb, br, bg, bb, a) => {
          const x0 = Math.trunc(x), y0 = Math.trunc(y), ww = Math.trunc(w), hh = Math.trunc(h);
          for (let py = y0; py < y0 + hh; py++)
            for (let px = x0; px < x0 + ww; px++) blendPx(px, py, bgr, bgg, bgb, a);
          for (let px = x0; px < x0 + ww; px++) { putPx(px, y0, br, bg, bb); putPx(px, y0 + hh - 1, br, bg, bb); }
          for (let py = y0; py < y0 + hh; py++) { putPx(x0, py, br, bg, bb); putPx(x0 + ww - 1, py, br, bg, bb); }
        },
        text: (x, y, msg, r, gr, b) => {
          let cx = Math.trunc(x);
          const cy = Math.trunc(y);
          for (const rawCh of Array.from(String(msg))) {
            const cols = GLYPHS[rawCh] || GLYPHS[trUpper(rawCh)] || GLYPHS[rawCh.toUpperCase()] || [0, 0, 0, 0, 0];
            for (let c = 0; c < 5; c++)
              for (let row = 0; row < 7; row++)
                if ((cols[c] >> row) & 1) putPx(cx + c, cy + row, r, gr, b);
            cx += 6;
          }
        },
        text_scaled: (x, y, msg, scale, r, gr, b) => {
          let cx = Math.trunc(x);
          const cy = Math.trunc(y);
          const sc = Math.max(1, Math.min(12, Math.trunc(Number(scale) || 1)));
          for (const rawCh of Array.from(String(msg))) {
            const cols = GLYPHS[rawCh] || GLYPHS[trUpper(rawCh)] || GLYPHS[rawCh.toUpperCase()] || [0, 0, 0, 0, 0];
            for (let c = 0; c < 5; c++)
              for (let row = 0; row < 7; row++)
                if ((cols[c] >> row) & 1)
                  for (let sy = 0; sy < sc; sy++)
                    for (let sx = 0; sx < sc; sx++) putPx(cx + c * sc + sx, cy + row * sc + sy, r, gr, b);
            cx += 6 * sc;
          }
        },
        text_center: (cx, y, msg, scale, r, gr, b) => {
          const chars = Array.from(String(msg));
          const sc = Math.max(1, Math.min(12, Math.trunc(Number(scale) || 1)));
          let x = Math.trunc(cx - (chars.length * 6 * sc - sc) / 2);
          const cy = Math.trunc(y);
          for (const rawCh of chars) {
            const cols = GLYPHS[rawCh] || GLYPHS[trUpper(rawCh)] || GLYPHS[rawCh.toUpperCase()] || [0, 0, 0, 0, 0];
            for (let c = 0; c < 5; c++)
              for (let row = 0; row < 7; row++)
                if ((cols[c] >> row) & 1)
                  for (let sy = 0; sy < sc; sy++)
                    for (let sx = 0; sx < sc; sx++) putPx(x + c * sc + sx, cy + row * sc + sy, r, gr, b);
            x += 6 * sc;
          }
        },
        begin_3d: () => { g.triCount = 0; },
        end_3d: () => {},
        set_aa: () => {},
        set_shadows: () => {},
        set_shadow_res: () => {},
        set_bloom: () => {},
        set_tonemap: () => {},
        set_material: () => {},
        tex_new: () => 0,
        tex_free: () => {},
        tex_set_pixel: () => {},
        tex_load_bmp: () => 0,
        tex_procedural: () => 0,
        bind_texture: () => {},
        set_camera3d: (x, y, z, yaw, pitch, fov) => {
          g.camX = Number(x) || 0; g.camY = Number(y) || 0; g.camZ = Number(z) || 0;
          g.camYaw = Number(yaw) || 0; g.camPitch = Math.max(-89, Math.min(89, Number(pitch) || 0));
          g.camRoll = 0; g.camFov = Math.max(20, Math.min(130, Number(fov) || 70));
        },
        set_camera3d_roll: (x, y, z, yaw, pitch, roll, fov) => {
          g.camX = Number(x) || 0; g.camY = Number(y) || 0; g.camZ = Number(z) || 0;
          g.camYaw = Number(yaw) || 0; g.camPitch = Math.max(-89, Math.min(89, Number(pitch) || 0));
          g.camRoll = Number(roll) || 0; g.camFov = Math.max(20, Math.min(130, Number(fov) || 70));
        },
        look_at3d: (tx, ty, tz) => {
          const dx = tx - g.camX, dy = ty - g.camY, dz = tz - g.camZ;
          g.camYaw = (Math.atan2(dx, -dz) * 180) / Math.PI;
          g.camPitch = Math.max(-89, Math.min(89, (Math.atan2(dy, Math.hypot(dx, dz)) * 180) / Math.PI));
        },
        camera_move: (fwd, right, up) => {
          const yr = (g.camYaw * Math.PI) / 180;
          g.camX += Math.sin(yr) * fwd + Math.cos(yr) * right;
          g.camZ += -Math.cos(yr) * fwd + Math.sin(yr) * right;
          g.camY += up;
        },
        camera_rotate: (dyaw, dpitch) => {
          g.camYaw += Number(dyaw) || 0;
          g.camPitch = Math.max(-89, Math.min(89, g.camPitch + (Number(dpitch) || 0)));
        },
        camera_x: () => g.camX,
        camera_y: () => g.camY,
        camera_z: () => g.camZ,
        camera_yaw: () => g.camYaw,
        camera_pitch: () => g.camPitch,
        set_fov: (fov) => { g.camFov = Math.max(20, Math.min(130, Number(fov) || 70)); },
        set_clip_planes: (n, f) => { g.nearClip = Math.max(0.02, Number(n) || 0.1); g.farClip = Math.max(g.nearClip + 1, Number(f) || 250); },
        set_backface_cull: (en) => { g.backfaceCull = Boolean(en); },
        set_wireframe: (en) => { g.wireframe = Boolean(en); },
        set_ambient_light: () => {},
        set_light_dir: () => {},
        add_point_light: () => {},
        clear_lights: () => {},
        set_fog: () => {},
        set_sky_gradient: (tr, tg, tb, br, bg, bb) => { g.skyTop = [tr, tg, tb]; g.skyBot = [br, bg, bb]; },
        draw_sky: () => {
          if (!g.initialized) return;
          const focal = (g.height * 0.5) / Math.tan((g.camFov * 0.5 * Math.PI) / 180);
          const h = Math.max(0, Math.min(g.height, Math.trunc(g.height * 0.5 + focal * Math.tan((g.camPitch * Math.PI) / 180))));
          for (let y = 0; y < g.height; y++) {
            const t = y < h ? (h > 0 ? y / h : 1) : 1;
            const cr = Math.trunc(g.skyTop[0] + (g.skyBot[0] - g.skyTop[0]) * t);
            const cg = Math.trunc(g.skyTop[1] + (g.skyBot[1] - g.skyTop[1]) * t);
            const cb = Math.trunc(g.skyTop[2] + (g.skyBot[2] - g.skyTop[2]) * t);
            for (let x = 0; x < g.width; x++) putPx(x, y, cr, cg, cb);
          }
        },
        box3d: () => { g.triCount += 12; },
        cube3d: () => { g.triCount += 12; },
        plane3d: () => { g.triCount += 2; },
        floor_checker3d: (_x, _y, _z, _s, tiles) => { g.triCount += Math.max(1, Math.trunc(tiles || 1)) ** 2 * 2; },
        sphere3d: () => { g.triCount += 64; },
        cylinder3d: () => { g.triCount += 48; },
        cone3d: () => { g.triCount += 24; },
        pyramid3d: () => { g.triCount += 6; },
        torus3d: () => { g.triCount += 96; },
        terrain3d: () => { g.triCount += 64; },
        grid3d: () => {},
        line3d: () => {},
        triangle3d: () => { g.triCount += 1; },
        quad3d: () => { g.triCount += 2; },
        cube_wire3d: () => {},
        axes3d: () => {},
        billboard3d: () => { g.triCount += 2; },
        particle3d: () => { g.triCount += 2; },
        mesh_new: () => { g.meshes.push([]); return g.meshes.length - 1; },
        mesh_clear: (id) => { if (g.meshes[id]) g.meshes[id] = []; },
        mesh_add_tri: (id, ...rest) => { if (g.meshes[id]) g.meshes[id].push(rest); },
        mesh_add_tri_uv: (id, ...rest) => { if (g.meshes[id]) g.meshes[id].push(rest); },
        mesh_recompute_normals: () => {},
        mesh_draw: (id) => { if (g.meshes[id]) g.triCount += g.meshes[id].length; },
        dist3d: (x1, y1, z1, x2, y2, z2) => Math.hypot(x2 - x1, y2 - y1, z2 - z1),
        collide_aabb3d: (x1, y1, z1, w1, h1, d1, x2, y2, z2, w2, h2, d2) =>
          Math.abs(x1 - x2) * 2 < (w1 + w2) && Math.abs(y1 - y2) * 2 < (h1 + h2) && Math.abs(z1 - z2) * 2 < (d1 + d2),
        collide_sphere3d: (x1, y1, z1, r1, x2, y2, z2, r2) => {
          const dx = x1 - x2, dy = y1 - y2, dz = z1 - z2;
          return dx * dx + dy * dy + dz * dz <= (r1 + r2) * (r1 + r2);
        },
        ray_sphere_hit: (ox, oy, oz, dx, dy, dz, cx, cy, cz, r) => {
          const len = Math.hypot(dx, dy, dz) || 1;
          const ndx = dx / len, ndy = dy / len, ndz = dz / len;
          const ocx = ox - cx, ocy = oy - cy, ocz = oz - cz;
          const b = ocx * ndx + ocy * ndy + ocz * ndz;
          const c = ocx * ocx + ocy * ocy + ocz * ocz - r * r;
          const disc = b * b - c;
          if (disc < 0) return -1;
          const s = Math.sqrt(disc);
          if (-b - s >= 0) return -b - s;
          return -b + s >= 0 ? -b + s : -1;
        },
        project_x3d: () => -1,
        project_y3d: () => -1,
        triangle_count: () => g.triCount,
        present: () => {
          if (!g.initialized) return;
          g.prevMockKeys = new Map(g.mockKeys);
          const now = process.hrtime.bigint();
          const dt = Number(now - g.lastTp) / 1e9;
          g.lastDelta = dt > 0 ? Math.min(dt, 0.25) : 0.001;
          g.currentFps = dt > 0.0001 ? 1.0 / dt : 60.0;
          g.lastTp = now;
          g.frameCount++;
        },
        close: () => { g.open = false; },
        save_frame: (outPath) => {
          if (!g.initialized || !outPath) return false;
          const p = String(outPath);
          if (p.toLowerCase().endsWith('.bmp')) {
            const rowBytes = (g.width * 3 + 3) & ~3;
            const imgSize = rowBytes * g.height;
            const fileSize = 54 + imgSize;
            const buf = Buffer.alloc(fileSize);
            buf.write('BM', 0);
            buf.writeUInt32LE(fileSize, 2);
            buf.writeUInt32LE(54, 10);
            buf.writeUInt32LE(40, 14);
            buf.writeInt32LE(g.width, 18);
            buf.writeInt32LE(g.height, 22);
            buf.writeUInt16LE(1, 26);
            buf.writeUInt16LE(24, 28);
            buf.writeUInt32LE(imgSize, 34);
            for (let y = g.height - 1; y >= 0; y--) {
              const dstRow = 54 + (g.height - 1 - y) * rowBytes;
              for (let x = 0; x < g.width; x++) {
                const src = (y * g.width + x) * 3;
                const dst = dstRow + x * 3;
                buf[dst] = g.rgb[src + 2];
                buf[dst + 1] = g.rgb[src + 1];
                buf[dst + 2] = g.rgb[src];
              }
            }
            fs.writeFileSync(p, buf);
            return true;
          }
          const hdr = Buffer.from(`P6\n${g.width} ${g.height}\n255\n`, 'ascii');
          fs.writeFileSync(p, Buffer.concat([hdr, g.rgb]));
          return true;
        },
        key_down: (k) => Boolean(g.mockKeys.get(String(k).toUpperCase())),
        key_pressed: (k) => { const u = String(k).toUpperCase(); return Boolean(g.mockKeys.get(u)) && !Boolean(g.prevMockKeys.get(u)); },
        key_released: (k) => { const u = String(k).toUpperCase(); return !Boolean(g.mockKeys.get(u)) && Boolean(g.prevMockKeys.get(u)); },
        mock_key: (k, down) => { g.mockKeys.set(String(k).toUpperCase(), Boolean(down)); },
        mouse_x: () => g.mouseX,
        mouse_y: () => g.mouseY,
        mouse_dx: () => g.mouseDx,
        mouse_dy: () => g.mouseDy,
        mouse_wheel: () => g.mouseWheel,
        mouse_down: (btn = 'LEFT') => {
          const u = String(btn).toUpperCase();
          if (u === 'RIGHT') return g.mouseRight;
          if (u === 'MIDDLE') return g.mouseMiddle;
          return g.mouseLeft;
        },
        collide_rect: (x1, y1, w1, h1, x2, y2, w2, h2) =>
          x1 < x2 + w2 && x1 + w1 > x2 && y1 < y2 + h2 && y1 + h1 > y2,
        collide_point_rect: (px, py, x, y, w, h) => px >= x && px < x + w && py >= y && py < y + h,
        collide_circle: (x1, y1, r1, x2, y2, r2) => {
          const dx = x1 - x2, dy = y1 - y2;
          return dx * dx + dy * dy <= (r1 + r2) * (r1 + r2);
        },
        fps: () => g.currentFps,
        delta: () => g.lastDelta,
        time_elapsed: () => g.initialized ? Number(process.hrtime.bigint() - g.startTp) / 1e9 : 0,
        frame_count: () => g.frameCount,
        width: () => g.width,
        height: () => g.height,
      },
      crypto: {
        sha256: (s) => crypto.createHash('sha256').update(String(s)).digest('hex'),
        b64_encode: (s) => Buffer.from(String(s), 'utf8').toString('base64'),
        b64_decode: (s) => Buffer.from(String(s), 'base64').toString('utf8'),
        hex_encode: (s) => Buffer.from(String(s), 'utf8').toString('hex'),
      },
      path: {
        join: (a, b) => path.join(String(a), String(b)),
        basename: (p) => path.basename(String(p)),
        dirname: (p) => path.dirname(String(p)),
        ext: (p) => path.extname(String(p)),
      },
      tr: {
        upper: (s) => trUpper(s),
        lower: (s) => trLower(s),
        title: (s) => trTitle(s),
        fold: (s) => trFold(s),
        slug: (s) => trSlug(s),
        compare: (a, b) => trCompare(a, b),
        is_vowel: (ch) => trIsVowel(ch),
        count_vowels: (s) => trCountVowels(s),
        word_count: (s) => trWordCount(s),
        number_to_words: (n) => trNumberToWords(n),
      },
      vec: {
        len3: (x, y, z) => Math.sqrt(x * x + y * y + z * z),
        dist3: (x1, y1, z1, x2, y2, z2) => Math.hypot(x2 - x1, y2 - y1, z2 - z1),
        dot3: (x1, y1, z1, x2, y2, z2) => x1 * x2 + y1 * y2 + z1 * z2,
        lerp: (a, b, t) => a + (b - a) * t,
        clamp: (x, lo, hi) => Math.max(lo, Math.min(hi, x)),
        smoothstep: (e0, e1, x) => {
          const d = e1 - e0;
          const t = Math.abs(d) > 1e-12 ? Math.max(0, Math.min(1, (x - e0) / d)) : 0;
          return t * t * (3 - 2 * t);
        },
        remap: (v, a, b, c, d) => {
          const den = b - a;
          const t = Math.abs(den) > 1e-12 ? (v - a) / den : 0;
          return c + (d - c) * t;
        },
        deg: (rad) => rad * (180 / Math.PI),
        rad: (deg) => deg * (Math.PI / 180),
        angle2d: (x1, y1, x2, y2) => Math.atan2(y2 - y1, x2 - x1) * (180 / Math.PI),
      },
      color: (() => {
        const parseHex = (h) => {
          let s = String(h || '').trim();
          if (s.startsWith('#')) s = s.slice(1);
          if (s.length === 3) s = s[0] + s[0] + s[1] + s[1] + s[2] + s[2];
          if (s.length < 6) return 0;
          return parseInt(s.slice(0, 6), 16) || 0;
        };
        const hslToRgb = (h, s, l) => {
          h = ((h % 360) + 360) % 360;
          s = Math.max(0, Math.min(1, s));
          l = Math.max(0, Math.min(1, l));
          const c = (1 - Math.abs(2 * l - 1)) * s;
          const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
          const m = l - c * 0.5;
          let r = 0, g = 0, b = 0;
          if (h < 60) { r = c; g = x; }
          else if (h < 120) { r = x; g = c; }
          else if (h < 180) { g = c; b = x; }
          else if (h < 240) { g = x; b = c; }
          else if (h < 300) { r = x; b = c; }
          else { r = c; b = x; }
          const cl = (v) => Math.max(0, Math.min(255, Math.round((v + m) * 255)));
          return [cl(r), cl(g), cl(b)];
        };
        const cl = (v) => Math.max(0, Math.min(255, Math.round(v)));
        return {
          rgb_hex: (r, g, b) => '#' + [r, g, b].map((v) => cl(v).toString(16).toUpperCase().padStart(2, '0')).join(''),
          hex_r: (h) => (parseHex(h) >> 16) & 0xFF,
          hex_g: (h) => (parseHex(h) >> 8) & 0xFF,
          hex_b: (h) => parseHex(h) & 0xFF,
          lerp_r: (a, b, t) => cl(a + (b - a) * t),
          lerp_g: (a, b, t) => cl(a + (b - a) * t),
          lerp_b: (a, b, t) => cl(a + (b - a) * t),
          hsl_r: (h, s, l) => hslToRgb(h, s, l)[0],
          hsl_g: (h, s, l) => hslToRgb(h, s, l)[1],
          hsl_b: (h, s, l) => hslToRgb(h, s, l)[2],
          luma: (r, g, b) => 0.2126 * r + 0.7152 * g + 0.0722 * b,
        };
      })(),
      timer: {
        now_ms: () => Math.trunc(performance.now()),
        now_us: () => Math.trunc(performance.now() * 1000),
        since_ms: (start) => Math.trunc(performance.now()) - Math.trunc(Number(start) || 0),
        format_ms: (ms) => {
          const v = Math.max(0, Math.trunc(Number(ms) || 0));
          if (v < 1000) return `${v} ms`;
          if (v < 60000) return `${(v / 1000).toFixed(2)} sn`;
          return `${Math.trunc(v / 60000)} dk ${((v % 60000) / 1000).toFixed(2)} sn`;
        },
        fps_from_ms: (fms) => (fms > 1e-6 ? 1000 / fms : 0),
      },
      ffi: {
        load: () => 0,
        close: () => false,
        has: () => false,
        call_i64_0: () => 0,
        call_i64_1: () => 0,
        call_i64_2: () => 0,
        call_i64_3: () => 0,
        call_f64_0: () => 0.0,
        call_f64_1: () => 0.0,
        call_f64_2: () => 0.0,
        call_f64_3: () => 0.0,
        call_str_0: () => '',
        call_str_1: () => '',
      },
    };
  }

  loadProgram(filePath, globalEnv) {
    const abs = path.resolve(filePath);
    if (this.visitedFiles.has(abs)) return null;
    this.visitedFiles.add(abs);
    if (!fs.existsSync(abs)) {
      throw new LxDiagnostic('FileNotFoundError', `cannot open file '${filePath}'`, filePath, 1, 1, 1, 'Check that the file path is spelled correctly.');
    }

    const src = fs.readFileSync(abs, 'utf8');
    this.sources.set(filePath, src);
    this.currentFile = filePath;
    const prog = new Parser(tokenize(src, filePath), filePath).parseProgram();
    this.validatePackage(prog, filePath);
    const baseDir = path.dirname(abs);

    for (const imp of prog.imports) {
      const dotted = imp.join('.');
      if (this.stdlibRegistry && this.stdlibRegistry[dotted]) {
        globalEnv.set(dotted, this.stdlibRegistry[dotted]);
        continue;
      }
      const rel = imp.join('/') + '.lx';
      const candidates = [
        path.join(baseDir, rel),
        path.join(path.dirname(baseDir), rel),
        path.resolve(rel),
      ];
      const found = candidates.find((p) => fs.existsSync(p));
      if (found) {
        const sub = this.loadProgram(found, globalEnv);
        if (sub) this.execBlock(sub.topStmts, globalEnv);
      }
    }

    for (const e of prog.enums) {
      const obj = {};
      e.variants.forEach((v, idx) => { obj[v] = idx; });
      this.enums.set(e.name, obj);
      globalEnv.set(e.name, obj);
    }
    for (const c of prog.classes) this.classes.set(c.name, c);
    for (const f of prog.functions) this.functions.set(f.name, f);
    return prog;
  }

  run(entryPath) {
    const rootScope = new Map();
    const mods = this.stdlibModules();
    this.stdlibRegistry = mods;
    rootScope.set('print', (...args) => {
      for (const a of args) this.stdout(this.formatVal(a));
    });
    rootScope.set('println', (...args) => {
      if (args.length === 0) this.stdout('');
      else for (const a of args) this.stdout(this.formatVal(a));
    });
    rootScope.set('input', mods.io.input);
    rootScope.set('len', (x) => (x instanceof Map ? x.size : typeof x === 'string' ? Array.from(x).length : x && x.length !== undefined ? x.length : 0));
    rootScope.set('to_str', (x) => this.formatVal(x));
    rootScope.set('to_int', (x) => parseInt(x, 10) || 0);
    rootScope.set('to_float', (x) => parseFloat(x) || 0);
    rootScope.set('assert', (cond, msg = 'assertion failed') => {
      if (!cond) throw new ThrowSignal(String(msg));
    });

    this.entryFile = entryPath;
    const prog = this.loadProgram(entryPath, rootScope);
    if (!prog) return;
    this.execBlock(prog.topStmts, rootScope);
    if (this.functions.has('main')) {
      this.callFn(this.functions.get('main'), [], rootScope, null);
    }
  }

  lookup(env, name) {
    for (let e = env; e; e = e.__parent) {
      if (e.has(name)) return e;
    }
    return null;
  }

  allNames(env) {
    const names = [];
    for (let e = env; e; e = e.__parent) {
      for (const k of e.keys()) names.push(k);
    }
    return names;
  }

  newScope(parent) {
    const m = new Map();
    m.__parent = parent;
    m.__consts = new Set();
    return m;
  }

  execBlock(stmts, env) {
    for (const s of stmts) this.execStmt(s, env);
  }

  execStmt(s, env) {
    switch (s.kind) {
      case 'VarDecl': {
        const val = s.init ? this.evalExpr(s.init, env) : null;
        env.set(s.name, val);
        if (!env.__consts) env.__consts = new Set();
        if (s.isConst) env.__consts.add(s.name);
        else env.__consts.delete(s.name);
        break;
      }
      case 'Assign': {
        const rhs = this.evalExpr(s.value, env);
        const applyOp = (cur, op, v) => {
          if (op === '=') return v;
          if (op === '+=') return cur + v;
          if (op === '-=') return cur - v;
          if (op === '*=') return cur * v;
          if (op === '/=') {
            if (v === 0) throw new ThrowSignal('Division by zero');
            return cur / v;
          }
          if (op === '%=') return cur % v;
          return v;
        };
        if (s.target.kind === 'Ident') {
          const owner = this.lookup(env, s.target.name);
          if (!owner) {
            throw new LxDiagnostic('NameError', `name '${s.target.name}' is not defined`, this.currentFile, s.span.line, s.span.col, s.target.name.length);
          }
          if (owner.__consts && owner.__consts.has(s.target.name)) {
            throw new LxDiagnostic('ConstError', `cannot reassign constant '${s.target.name}'`, this.currentFile, s.span.line, s.span.col, s.target.name.length);
          }
          owner.set(s.target.name, applyOp(owner.get(s.target.name), s.op, rhs));
        } else if (s.target.kind === 'Member') {
          const obj = this.evalExpr(s.target.obj, env);
          obj[s.target.field] = applyOp(obj[s.target.field], s.op, rhs);
        } else if (s.target.kind === 'Index') {
          const cont = this.evalExpr(s.target.obj, env);
          const idx = this.evalExpr(s.target.index, env);
          if (cont instanceof Map) {
            const k = String(idx);
            cont.set(k, applyOp(cont.get(k), s.op, rhs));
          } else {
            cont[idx] = applyOp(cont[idx], s.op, rhs);
          }
        }
        break;
      }
      case 'Return':
        throw new ReturnSignal(s.value ? this.evalExpr(s.value, env) : undefined);
      case 'Throw':
        throw new ThrowSignal(this.formatVal(this.evalExpr(s.value, env)));
      case 'Try': {
        try {
          this.execBlock(s.tryBody, this.newScope(env));
        } catch (sig) {
          if (sig instanceof ThrowSignal) {
            const cenv = this.newScope(env);
            cenv.set(s.errName, sig.msg);
            this.execBlock(s.catchBody, cenv);
          } else {
            throw sig;
          }
        }
        break;
      }
      case 'Break':
        throw new BreakSignal();
      case 'Continue':
        throw new ContinueSignal();
      case 'If': {
        if (this.evalExpr(s.cond, env)) {
          this.execBlock(s.thenBranch, this.newScope(env));
        } else if (s.elseBranch) {
          this.execBlock(s.elseBranch, this.newScope(env));
        }
        break;
      }
      case 'Match': {
        const subj = this.evalExpr(s.subject, env);
        let matched = false;
        for (const c of s.cases) {
          if (subj === this.evalExpr(c.pattern, env)) {
            this.execBlock(c.body, this.newScope(env));
            matched = true;
            break;
          }
        }
        if (!matched && s.defaultBody) {
          this.execBlock(s.defaultBody, this.newScope(env));
        }
        break;
      }
      case 'While': {
        while (this.evalExpr(s.cond, env)) {
          try {
            this.execBlock(s.body, this.newScope(env));
          } catch (sig) {
            if (sig instanceof BreakSignal) break;
            if (sig instanceof ContinueSignal) continue;
            throw sig;
          }
        }
        break;
      }
      case 'For': {
        const loopScope = this.newScope(env);
        if (s.init) this.execStmt(s.init, loopScope);
        while (!s.cond || this.evalExpr(s.cond, loopScope)) {
          try {
            this.execBlock(s.body, this.newScope(loopScope));
          } catch (sig) {
            if (sig instanceof BreakSignal) break;
            if (sig instanceof ContinueSignal) {
              if (s.step) this.execStmt(s.step, loopScope);
              continue;
            }
            throw sig;
          }
          if (s.step) this.execStmt(s.step, loopScope);
        }
        break;
      }
      case 'ForRange': {
        const start = this.evalExpr(s.start, env);
        const end = this.evalExpr(s.end, env);
        for (let val = start; val < end; val++) {
          const sc = this.newScope(env);
          sc.set(s.varName, val);
          try {
            this.execBlock(s.body, sc);
          } catch (sig) {
            if (sig instanceof BreakSignal) break;
            if (sig instanceof ContinueSignal) continue;
            throw sig;
          }
        }
        break;
      }
      case 'ForIn': {
        const iter = this.evalExpr(s.iterable, env);
        const items = iter instanceof Map ? iter.keys() : iter;
        for (const item of items) {
          const sc = this.newScope(env);
          sc.set(s.varName, item);
          try {
            this.execBlock(s.body, sc);
          } catch (sig) {
            if (sig instanceof BreakSignal) break;
            if (sig instanceof ContinueSignal) continue;
            throw sig;
          }
        }
        break;
      }
      case 'ExprStmt':
        this.evalExpr(s.expr, env);
        break;
    }
  }

  callFn(fn, args, env, thisObj) {
    const scope = this.newScope(env);
    while (scope.__parent && scope.__parent.__parent) scope.__parent = scope.__parent.__parent;
    if (thisObj) scope.set('this', thisObj);
    fn.params.forEach((p, idx) => scope.set(p.name, args[idx]));
    try {
      this.execBlock(fn.body, scope);
    } catch (sig) {
      if (sig instanceof ReturnSignal) return sig.value;
      throw sig;
    }
    return undefined;
  }

  evalExpr(e, env) {
    switch (e.kind) {
      case 'Lit': return e.value;
      case 'This': {
        const owner = this.lookup(env, 'this');
        if (!owner) throw new LxDiagnostic('NameError', "'this' used outside class", this.currentFile, e.span.line, e.span.col, 4);
        return owner.get('this');
      }
      case 'Ident': {
        const owner = this.lookup(env, e.name);
        if (owner) return owner.get(e.name);
        if (this.functions.has(e.name)) return { __lxFn: this.functions.get(e.name) };
        if (this.stdlibRegistry && this.stdlibRegistry[e.name]) {
          throw new LxDiagnostic(
            'ImportError',
            `module '${e.name}' is used without 'import ${e.name};'`,
            this.currentFile, e.span.line, e.span.col, e.name.length,
            `Add 'import ${e.name};' at the top of this file.`
          );
        }
        let best = '';
        let bestDist = 3;
        for (const cand of this.allNames(env)) {
          const d = editDistance(e.name, cand);
          if (d < bestDist) { bestDist = d; best = cand; }
        }
        const hint = best ? `Did you mean '${best}'?` : 'Declare the variable before using it.';
        throw new LxDiagnostic('NameError', `name '${e.name}' is not defined`, this.currentFile, e.span.line, e.span.col, e.name.length, hint);
      }
      case 'ArrayLit':
        return this.trackObj(e.items.map((it) => this.evalExpr(it, env)));
      case 'MapLit': {
        const m = new Map();
        for (const [k, v] of e.entries) m.set(String(this.evalExpr(k, env)), this.evalExpr(v, env));
        return this.trackObj(m);
      }
      case 'Index': {
        const cont = this.evalExpr(e.obj, env);
        const idx = this.evalExpr(e.index, env);
        if (cont instanceof Map) return cont.has(String(idx)) ? cont.get(String(idx)) : null;
        if (Array.isArray(cont)) {
          if (idx < 0 || idx >= cont.length) throw new ThrowSignal(`Array index ${idx} out of bounds`);
          return cont[idx];
        }
        if (typeof cont === 'string') {
          const chars = Array.from(cont);
          return idx >= 0 && idx < chars.length ? chars[idx] : '';
        }
        throw new LxDiagnostic('TypeError', 'object is not indexable', this.currentFile, e.span.line, e.span.col);
      }
      case 'Member': {
        const obj = this.evalExpr(e.obj, env);
        if (typeof obj === 'string') {
          if (e.field === 'len') return () => Array.from(obj).length;
          if (e.field === 'char_len') return () => Array.from(obj).length;
          if (e.field === 'byte_len') return () => Buffer.byteLength(obj, 'utf8');
          if (e.field === 'is_empty') return () => obj.length === 0;
          if (e.field === 'upper') return () => trUpper(obj);
          if (e.field === 'lower') return () => trLower(obj);
          if (e.field === 'title') return () => trTitle(obj);
          if (e.field === 'capitalize') return () => trCapitalize(obj);
          if (e.field === 'reverse') return () => Array.from(obj).reverse().join('');
          if (e.field === 'slugify') return () => trSlug(obj);
          if (e.field === 'pad_left') return (w, fill = ' ') => {
            const len = Array.from(obj).length;
            const width = Math.trunc(Number(w) || 0);
            if (len >= width) return obj;
            const unit = Array.from(String(fill || ' '))[0] || ' ';
            return unit.repeat(width - len) + obj;
          };
          if (e.field === 'pad_right') return (w, fill = ' ') => {
            const len = Array.from(obj).length;
            const width = Math.trunc(Number(w) || 0);
            if (len >= width) return obj;
            const unit = Array.from(String(fill || ' '))[0] || ' ';
            return obj + unit.repeat(width - len);
          };
          if (e.field === 'trim') return () => obj.trim();
          if (e.field === 'contains') return (sub) => obj.includes(String(sub));
          if (e.field === 'starts_with') return (p) => obj.startsWith(String(p));
          if (e.field === 'ends_with') return (s) => obj.endsWith(String(s));
          if (e.field === 'replace') return (a, b) => obj.split(String(a)).join(String(b));
          if (e.field === 'split') return (sep) => {
            const s = String(sep);
            return this.trackObj(s === '' ? Array.from(obj) : obj.split(s));
          };
          if (e.field === 'substr') return (st, l) => {
            const chars = Array.from(obj);
            const s = Math.trunc(Number(st) || 0);
            const n = Math.trunc(Number(l) || 0);
            if (s < 0 || n <= 0 || s >= chars.length) return '';
            return chars.slice(s, s + n).join('');
          };
          if (e.field === 'index_of') return (sub) => obj.indexOf(String(sub));
          if (e.field === 'repeat') return (n) => obj.repeat(Math.max(0, Math.trunc(Number(n) || 0)));
          if (e.field === 'char_at') return (i) => {
            const chars = Array.from(obj);
            const idx = Math.trunc(Number(i) || 0);
            return idx >= 0 && idx < chars.length ? chars[idx] : '';
          };
        }
        if (Array.isArray(obj)) {
          if (e.field === 'len') return () => obj.length;
          if (e.field === 'push') return (v) => { obj.push(v); };
          if (e.field === 'pop') return () => obj.pop();
          if (e.field === 'reverse') return () => { obj.reverse(); };
          if (e.field === 'clear') return () => { obj.length = 0; };
          if (e.field === 'index_of') return (v) => obj.findIndex((x) => this.formatVal(x) === this.formatVal(v));
          if (e.field === 'slice') return (st = 0, en = obj.length) => this.trackObj(obj.slice(st, en));
          if (e.field === 'contains') return (v) => obj.includes(v);
          if (e.field === 'join') return (sep = '') => obj.map((x) => this.formatVal(x)).join(String(sep));
        }
        if (obj instanceof Map) {
          if (e.field === 'len') return () => obj.size;
          if (e.field === 'has') return (k) => obj.has(String(k));
          if (e.field === 'remove') return (k) => { obj.delete(String(k)); };
          if (e.field === 'clear') return () => { obj.clear(); };
          if (e.field === 'get') return (k, def = null) => (obj.has(String(k)) ? obj.get(String(k)) : def);
          if (e.field === 'keys') return () => this.trackObj(Array.from(obj.keys()));
          if (e.field === 'values') return () => this.trackObj(Array.from(obj.values()));
        }
        if (obj && obj.__lxClass) {
          const cls = this.classes.get(obj.__lxClass);
          const method = cls && cls.methods.find((m) => m.name === e.field);
          if (method) return (...args) => this.callFn(method, args, env, obj);
        }
        if (obj === null || obj === undefined || !(e.field in obj)) {
          throw new LxDiagnostic('AttributeError', `object has no member '${e.field}'`, this.currentFile, e.span.line, e.span.col, e.field.length);
        }
        return obj[e.field];
      }
      case 'New': {
        const cls = this.classes.get(e.className);
        if (!cls) throw new LxDiagnostic('NameError', `class '${e.className}' is not defined`, this.currentFile, e.span.line, e.span.col, e.className.length);
        const inst = this.trackObj({ __lxClass: cls.name });
        for (const f of cls.fields) inst[f.name] = null;
        const args = e.args.map((a) => this.evalExpr(a, env));
        const init = cls.methods.find((m) => m.name === 'init');
        if (init) this.callFn(init, args, env, inst);
        return inst;
      }
      case 'Call': {
        const args = e.args.map((a) => this.evalExpr(a, env));
        const callee = this.evalExpr(e.callee, env);
        if (typeof callee === 'function') return callee(...args);
        if (callee && callee.__lxFn) return this.callFn(callee.__lxFn, args, env, null);
        throw new LxDiagnostic('TypeError', 'target is not callable', this.currentFile, e.span.line, e.span.col);
      }
      case 'Unary': {
        const v = this.evalExpr(e.expr, env);
        return e.op === '-' ? -v : !v;
      }
      case 'Ternary':
        return this.evalExpr(e.cond, env) ? this.evalExpr(e.thenExpr, env) : this.evalExpr(e.elseExpr, env);
      case 'Bin': {
        if (e.op === '&&') return Boolean(this.evalExpr(e.lhs, env) && this.evalExpr(e.rhs, env));
        if (e.op === '||') return Boolean(this.evalExpr(e.lhs, env) || this.evalExpr(e.rhs, env));
        const l = this.evalExpr(e.lhs, env);
        const r = this.evalExpr(e.rhs, env);
        switch (e.op) {
          case '+': return l + r;
          case '-': return l - r;
          case '*': return l * r;
          case '/':
            if (r === 0) throw new ThrowSignal('Division by zero');
            return Number.isInteger(l) && Number.isInteger(r) ? Math.trunc(l / r) : l / r;
          case '%': return l % r;
          case '**': return Math.pow(l, r);
          case '==': return l === r;
          case '!=': return l !== r;
          case '<': return l < r;
          case '<=': return l <= r;
          case '>': return l > r;
          case '>=': return l >= r;
        }
      }
    }
  }
}

function runLityxFile(filePath, writeOut = (s) => process.stdout.write(s + '\n'), writeErr = (s) => process.stderr.write(s + '\n')) {
  const target = !fs.existsSync(filePath) && !filePath.endsWith('.lx') && fs.existsSync(filePath + '.lx')
    ? filePath + '.lx'
    : filePath;
  const vm = new LityxVM(writeOut);
  try {
    vm.run(target);
    return 0;
  } catch (err) {
    if (err instanceof LxDiagnostic) {
      const src = vm.sources.get(err.file) || (fs.existsSync(err.file) ? fs.readFileSync(err.file, 'utf8') : '');
      writeErr(formatDiagnostic(err, src));
    } else if (err instanceof ThrowSignal) {
      writeErr(`  File "${vm.currentFile}"\nRuntimeError: ${err.msg}`);
    } else {
      writeErr(`Error: ${err.message}`);
    }
    return 1;
  }
}

function checkLityxFile(filePath, writeOut = (s) => process.stdout.write(s + '\n'), writeErr = (s) => process.stderr.write(s + '\n')) {
  const vm = new LityxVM(writeOut);
  try {
    const src = fs.readFileSync(filePath, 'utf8');
    vm.sources.set(filePath, src);
    const prog = new Parser(tokenize(src, filePath), filePath).parseProgram();
    vm.validatePackage(prog, filePath);
    writeOut(`OK: ${filePath}`);
    return 0;
  } catch (err) {
    if (err instanceof LxDiagnostic) {
      const src = fs.existsSync(err.file) ? fs.readFileSync(err.file, 'utf8') : '';
      writeErr(formatDiagnostic(err, src));
    } else {
      writeErr(`Error: ${err.message}`);
    }
    return 1;
  }
}

function runLityxInMemory(filePath) {
  let output = '';
  let diagnostic = '';
  const code = runLityxFile(
    filePath,
    (line) => { output += line + '\n'; },
    (errLine) => { diagnostic += (diagnostic ? '\n' : '') + errLine; }
  );
  return { ok: code === 0, exitCode: code, output, diagnostic };
}

module.exports = { runLityxFile, runLityxInMemory, checkLityxFile, LityxVM };

if (require.main === module) {
  const args = process.argv.slice(2);
  const cmd = args[0];
  if (cmd === 'run') {
    if (!args[1]) {
      console.error('Usage: lx run <class.lx> | lx run test <model.lai> | lx runai <model.lai>');
      process.exit(1);
    }
    if (args[1] === 'test') {
      const modelPath = args[2] || 'model.lai';
      const { spawnSync } = require('child_process');
      const name = process.platform === 'win32' ? 'lx-fast.exe' : 'lx-fast';
      const bundled = path.join(__dirname, name);
      const home = process.env.USERPROFILE || process.env.HOME || require('os').homedir();
      const lxHome = path.join(home, '.lityx');
      const homeBin = path.join(lxHome, 'bin', name);
      const revFile = path.join(lxHome, '.fast_rev');
      const rev = fs.existsSync(revFile) ? fs.readFileSync(revFile, 'utf8').trim() : '';
      const fast = fs.existsSync(bundled)
        ? bundled
        : (fs.existsSync(homeBin) && rev === '20.2.19-lai1' ? homeBin : '');
      if (fast) {
        const res = spawnSync(fast, ['run', 'test', modelPath], { stdio: 'inherit' });
        process.exit(res.status || 0);
      }
      console.error(`Lityx Error: up-to-date native LAI1 test engine (${name}) not found. Install g++ or clang++ and run 'lx setup' (log: ${path.join(lxHome, 'setup.log')}).`);
      process.exit(1);
    }
    process.exit(runLityxFile(args[1]));
  } else if (cmd === 'runai' || cmd === 'chat') {
    const passArgs = args.slice(1);
    if (passArgs.length === 0) passArgs.push('model.lai');
    const { spawnSync } = require('child_process');
    const name = process.platform === 'win32' ? 'lx-fast.exe' : 'lx-fast';
    const bundled = path.join(__dirname, name);
    const home = process.env.USERPROFILE || process.env.HOME || require('os').homedir();
    const lxHome = path.join(home, '.lityx');
    const homeBin = path.join(lxHome, 'bin', name);
    const revFile = path.join(lxHome, '.fast_rev');
    const rev = fs.existsSync(revFile) ? fs.readFileSync(revFile, 'utf8').trim() : '';
    const fast = fs.existsSync(bundled)
      ? bundled
      : (fs.existsSync(homeBin) && rev === '20.2.19-lai1' ? homeBin : '');
    if (fast) {
      const res = spawnSync(fast, [cmd, ...passArgs], { stdio: 'inherit' });
      process.exit(res.status || 0);
    }
    console.error(`Lityx Error: up-to-date native LAI1 engine (${name}) not found. Install g++ or clang++ and run 'lx setup'.`);
    process.exit(1);
  } else if (cmd === 'check') {
    if (!args[1]) process.exit(1);
    process.exit(checkLityxFile(args[1]));
  } else if (cmd === 'version' || cmd === '--version' || cmd === '-v') {
    console.log('lityx (lx) 20.0.0');
  } else {
    console.error(`Unknown command: ${cmd}`);
    process.exit(1);
  }
}
