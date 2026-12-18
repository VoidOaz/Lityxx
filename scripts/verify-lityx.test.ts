import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFile, execFileSync, spawnSync } from 'node:child_process';
import { promisify } from 'node:util';
import { createRequire } from 'node:module';

const execFileAsync = promisify(execFile);

const require = createRequire(import.meta.url);
const ROOT = path.resolve(import.meta.dirname, '..');
const LX_BIN = path.join(ROOT, 'vscode-lityx', 'bin', 'lx');
const LX_FAST = path.join(ROOT, 'compiler', 'cpp-vm', 'build', 'lx-fast');
const { runLityxInMemory } = require(path.join(ROOT, 'vscode-lityx', 'bin', 'lx-vm.js'));

test('VS Code extension manifest registers .lx language, logo, clean syntax, and lx commands', () => {
  const pkgPath = path.join(ROOT, 'vscode-lityx', 'package.json');
  const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8'));

  assert.equal(pkg.name, 'lityx');
  assert.equal(pkg.icon, 'images/lityx-icon.png');
  const lang = pkg.contributes.languages.find((l: { id: string }) => l.id === 'lityx');
  assert.ok(lang, 'lityx language registered');
  assert.deepEqual(lang.extensions, ['.lx']);
  assert.equal(lang.icon.dark, './icons/lityx-file.svg');

  const grammar = pkg.contributes.grammars.find((g: { language: string }) => g.language === 'lityx');
  assert.ok(grammar, 'TextMate grammar registered');

  const cmdIds = pkg.contributes.commands.map((c: { command: string }) => c.command);
  assert.ok(cmdIds.includes('lityx.runFile'));
  assert.ok(cmdIds.includes('lityx.runByName'));
  assert.ok(cmdIds.includes('lityx.buildFile'));
  assert.ok(cmdIds.includes('lityx.emitLlvm'));
});

test('Lityx custom SVG logo and icon theme exist without shield/sword motifs', () => {
  const svg = fs.readFileSync(path.join(ROOT, 'vscode-lityx', 'icons', 'lityx-file.svg'), 'utf8');
  assert.ok(svg.includes('<svg'));
  assert.ok(svg.includes('<polygon'));
  assert.ok(!svg.toLowerCase().includes('shield'));
  assert.ok(!svg.toLowerCase().includes('sword'));

  const iconTheme = JSON.parse(
    fs.readFileSync(path.join(ROOT, 'vscode-lityx', 'fileicons', 'lityx-icon-theme.json'), 'utf8')
  );
  assert.equal(iconTheme.fileExtensions.lx, '_lityx_file');
});

test('Packaged .vsix contains required OPC manifest, extension assets, and all compiler sources', () => {
  const vsixPath = path.join(ROOT, 'lityx-lang-1.0.0.vsix');
  assert.ok(fs.existsSync(vsixPath), 'lityx-lang-1.0.0.vsix must exist');

  const listOutput = execFileSync('python3', ['-m', 'zipfile', '-l', vsixPath], {
    encoding: 'utf8',
  });
  for (const required of [
    '[Content_Types].xml',
    'extension.vsixmanifest',
    'extension/package.json',
    'extension/extension.js',
    'extension/icons/lityx-file.svg',
    'extension/images/lityx-icon.png',
    'extension/syntaxes/lityx.tmLanguage.json',
    'extension/fileicons/lityx-icon-theme.json',
    'extension/bin/lx',
    'extension/bin/lx.cmd',
    'extension/bin/lx-vm.js',
    'extension/compiler/rust-frontend/src/token.rs',
    'extension/compiler/rust-frontend/src/lexer.rs',
    'extension/compiler/rust-frontend/src/parser.rs',
    'extension/compiler/rust-frontend/src/sema.rs',
    'extension/compiler/rust-frontend/src/llvm_ir.rs',
    'extension/compiler/cpp-runtime/src/lityx_gc.cpp',
    'extension/compiler/cpp-runtime/src/lityx_runtime.cpp',
    'extension/compiler/cpp-runtime/src/lityx_stdlib.cpp',
    'extension/compiler/cpp-vm/lityx_fast_vm.cpp',
  ]) {
    assert.ok(listOutput.includes(required), `Missing ${required} inside .vsix`);
  }
});

test('lx.cmd has no parenthesized if blocks that break Windows CMD parser', () => {
  const cmdContent = fs.readFileSync(path.join(ROOT, 'vscode-lityx', 'bin', 'lx.cmd'), 'utf8');
  assert.equal(/\bif\b[^\r\n]*\(/i.test(cmdContent), false, 'lx.cmd must not use multi-line if (...) blocks');
});

test('lx run executes test.lx, matematik.lx, showcase.lx, game_demo.lx, and system_http_json.lx', () => {
  const out1 = execFileSync(LX_BIN, ['run', path.join(ROOT, 'examples/src/main/test.lx')], { encoding: 'utf8' });
  assert.equal(out1.trim(), 'Hello World!');

  const out2 = execFileSync(LX_BIN, ['run', path.join(ROOT, 'examples/src/main/matematik.lx')], { encoding: 'utf8' });
  assert.equal(out2.trim(), '4');

  const out3 = execFileSync(LX_BIN, ['run', path.join(ROOT, 'examples/src/main/showcase.lx')], { encoding: 'utf8' });
  for (const expected of [
    'State: Running',
    'Vector length: 5',
    '5! = 120',
    '2 ** 10 = 1024',
    'Range 1..6 sum: 15',
    'LITYX LANG',
    'Joined: LITYX-LANG',
    'Map size: 3, ali=95',
    'Caught: Recoverable error',
  ]) {
    assert.ok(out3.includes(expected), `Missing '${expected}' in showcase output:\n${out3}`);
  }

  for (const relPath of ['examples/src/main/game_demo.lx', 'examples/src/main/system_http_json.lx']) {
    const absPath = path.join(ROOT, relPath);
    const nativeOut = execFileSync(LX_FAST, ['run', absPath], { encoding: 'utf8' });
    const vmRes = runLityxInMemory(absPath);
    assert.equal(vmRes.ok, true, `${relPath} failed in lx-vm.js: ${vmRes.diagnostic}`);
    if (relPath.includes('game_demo')) {
      assert.ok(nativeOut.includes('Frames rendered: 10'), nativeOut);
      assert.ok(nativeOut.includes('Circle collide: true'), nativeOut);
      assert.ok(vmRes.output.includes('Frames rendered: 10'), vmRes.output);
    } else {
      const expectedSha = crypto.createHash('sha256').update('lityx').digest('hex');
      assert.ok(nativeOut.includes('Parsed lang: Lityx'), nativeOut);
      assert.ok(nativeOut.includes('Parsed tag1: rust'), nativeOut);
      assert.ok(nativeOut.includes(expectedSha), nativeOut);
      assert.ok(vmRes.output.includes(expectedSha), vmRes.output);
      assert.ok(vmRes.output.includes('B64 decoded: Lityx Native'), vmRes.output);
    }
  }
});

test('Real OS filesystem, random, time, json, map iteration, and ligame BMP rendering in both engines', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'lityx-full-'));
  try {
    const progPath = path.join(tmpDir, 'full_suite.lx');
    const bmpNative = path.join(tmpDir, 'native_frame.bmp').replace(/\\/g, '/');
    const bmpVm = path.join(tmpDir, 'vm_frame.bmp').replace(/\\/g, '/');
    const subDir = path.join(tmpDir, 'sub').replace(/\\/g, '/');
    const dataFile = path.join(tmpDir, 'sub', 'notes.txt').replace(/\\/g, '/');

    const makeSource = (bmpOut: string) => `package full_suite;

import os;
import json;
import random;
import time;
import crypto;
import path;
import ligame;

// OS & Filesystem
assert(os.mkdir("${subDir}"), "mkdir failed");
assert(os.is_dir("${subDir}"), "is_dir failed");
assert(os.write_file("${dataFile}", "hello"), "write_file failed");
assert(os.append_file("${dataFile}", " lityx"), "append_file failed");
assert(os.is_file("${dataFile}"), "is_file failed");
assert(os.file_size("${dataFile}") == 11, "file_size should be 11");
assert(os.read_file("${dataFile}") == "hello lityx", "read_file mismatch");
var entries = os.list_dir("${subDir}");
assert(entries.contains("notes.txt"), "list_dir must include notes.txt");
assert(os.set_env("LITYX_TEST_ENV", "42"), "set_env failed");
assert(os.env("LITYX_TEST_ENV") == "42", "env mismatch");
assert(os.pid() > 0, "pid > 0");
assert(os.exec("echo hi_lityx") == "hi_lityx", "os.exec failed");

// Expanded collections, strings, JSON, for-in map
str txt = "abc-def";
assert(txt.index_of("def") == 4, "str.index_of failed");
assert("x".repeat(3) == "xxx", "str.repeat failed");
assert(txt[0] == "a", "str index failed");

var nums = [10, 20, 30, 40];
assert(nums.index_of(30) == 2, "arr.index_of failed");
var sub = nums.slice(1, 3);
assert(sub.len() == 2 && sub[0] == 20 && sub[1] == 30, "arr.slice failed");

var mp = {"k1": 1, "k2": 2};
assert(mp.get("missing", 99) == 99, "map.get default failed");
int key_count = 0;
for (k in mp) {
    key_count += 1;
}
assert(key_count == 2, "for-in map failed");

dyn parsed = json.parse("{\\"user\\":{\\"id\\":7,\\"roles\\":[\\"dev\\",\\"admin\\"]}}");
assert(parsed["user"]["id"] == 7, "nested json int failed");
assert(parsed["user"]["roles"][1] == "admin", "nested json array failed");
assert(json.valid("{\\"a\\":1}") && !json.valid("{bad"), "json.valid failed");

// Random & Time
random.seed(123);
int r1 = random.int(1, 1000);
random.seed(123);
int r2 = random.int(1, 1000);
assert(r1 == r2, "seeded random must be deterministic");
var deck = [1, 2, 3, 4];
random.shuffle(deck);
assert(deck.len() == 4, "shuffled length must remain 4");

int t0 = time.mono_ms();
time.sleep(15);
int t1 = time.mono_ms();
assert(t1 >= t0, "monotonic clock must not go backwards");
assert(time.format(0) == "1970-01-01 00:00:00", "time.format epoch check");

// ligame 2D rendering -> BMP file
ligame.set_headless(true);
ligame.init("Test2D", 64, 48);
ligame.clear(10, 20, 30);
ligame.rect(8, 8, 24, 16, 255, 80, 40);
ligame.circle(44, 24, 10, 40, 220, 120);
ligame.text(4, 36, "OK", 255, 255, 255);
ligame.present();
assert(ligame.save_frame("${bmpOut}"), "save_frame bmp failed");
ligame.close();

assert(os.remove("${dataFile}"), "remove failed");
print("FULL_SUITE_OK:" + crypto.hex_encode("lx"));
`;

    fs.writeFileSync(progPath, makeSource(bmpNative), 'utf8');
    const nativeOut = execFileSync(LX_FAST, ['run', progPath], { encoding: 'utf8' });
    assert.ok(nativeOut.includes('FULL_SUITE_OK:6c78'), nativeOut);
    const nativeBmp = fs.readFileSync(bmpNative);
    assert.equal(nativeBmp.subarray(0, 2).toString('ascii'), 'BM');
    assert.ok(nativeBmp.length > 54 + 64 * 48 * 3 - 10);

    fs.writeFileSync(progPath, makeSource(bmpVm), 'utf8');
    const vmRes = runLityxInMemory(progPath);
    assert.equal(vmRes.ok, true, vmRes.diagnostic);
    assert.ok(vmRes.output.includes('FULL_SUITE_OK:6c78'), vmRes.output);
    const vmBmp = fs.readFileSync(bmpVm);
    assert.equal(vmBmp.subarray(0, 2).toString('ascii'), 'BM');
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('Real live HTTP/1.1 GET, POST, JSON, and file download in both native lx-fast and lx-vm.js', async () => {
  const srv = http.createServer((req, res) => {
    const chunks: Buffer[] = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      const bodyStr = Buffer.concat(chunks).toString('utf8');
      if (req.url === '/hello' && req.method === 'GET') {
        res.writeHead(200, { 'Content-Type': 'application/json', 'X-Lityx': 'ok' });
        res.end(JSON.stringify({ msg: 'pong', count: 42 }));
        return;
      }
      if (req.url === '/echo' && req.method === 'POST') {
        res.writeHead(201, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ received: JSON.parse(bodyStr) }));
        return;
      }
      res.writeHead(404, { 'Content-Type': 'text/plain' });
      res.end('not found');
    });
  });

  await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', resolve));
  const addr = srv.address();
  const port = typeof addr === 'object' && addr ? addr.port : 0;
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'lityx-http-'));

  try {
    const dlFile = path.join(tmpDir, 'downloaded.json').replace(/\\/g, '/');
    const progPath = path.join(tmpDir, 'http_live.lx');
    const src = `package http_live;

import http;
import json;
import os;

str base = "http://127.0.0.1:${port}";
map g = http.get(base + "/hello");
assert(g["status"] == 200, "GET status must be 200");
assert(g["ok"], "GET ok must be true");
dyn gj = json.parse(to_str(g["body"]));
assert(gj["msg"] == "pong", "GET json msg mismatch");
assert(gj["count"] == 42, "GET json count mismatch");

map p = http.post(base + "/echo", "{\\"lang\\":\\"lityx\\"}", "application/json");
assert(p["status"] == 201, "POST status must be 201");
dyn pj = json.parse(to_str(p["body"]));
assert(pj["received"]["lang"] == "lityx", "POST echo mismatch");

assert(http.download(base + "/hello", "${dlFile}"), "http.download failed");
assert(os.exists("${dlFile}"), "downloaded file missing");
assert(os.read_file("${dlFile}").contains("pong"), "downloaded file content mismatch");

assert(http.url_encode("a b+c") == "a%20b%2Bc", "url_encode failed");
assert(http.url_decode("a%20b%2Bc") == "a b+c", "url_decode failed");

print("HTTP_LIVE_OK:" + to_str(gj["msg"]));
`;
    fs.writeFileSync(progPath, src, 'utf8');

    const { stdout: fastOut } = await execFileAsync(LX_FAST, ['run', progPath], { encoding: 'utf8' });
    assert.ok(fastOut.includes('HTTP_LIVE_OK:pong'), fastOut);

    const { stdout: vmOut } = await execFileAsync(
      process.execPath,
      [path.join(ROOT, 'vscode-lityx', 'bin', 'lx-vm.js'), 'run', progPath],
      { encoding: 'utf8' }
    );
    assert.ok(vmOut.includes('HTTP_LIVE_OK:pong'), vmOut);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
    await new Promise<void>((resolve) => srv.close(() => resolve()));
  }
});

test('Strict package-filename matching rejects mismatched or missing package with Python-style error', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'lityx-pkg-'));
  try {
    const mismatchFile = path.join(tmpDir, 'test.lx');
    fs.writeFileSync(mismatchFile, 'package testt;\n\nprint("hi");\n', 'utf8');

    const fastRes = spawnSync(LX_FAST, ['run', mismatchFile], { encoding: 'utf8' });
    assert.notEqual(fastRes.status, 0);
    assert.ok(fastRes.stderr.includes('File "'), fastRes.stderr);
    assert.ok(fastRes.stderr.includes('^^^^^'), fastRes.stderr);
    assert.ok(fastRes.stderr.includes('PackageError:'), fastRes.stderr);
    assert.ok(fastRes.stderr.includes('Hint:'), fastRes.stderr);

    const vmRes = runLityxInMemory(mismatchFile);
    assert.equal(vmRes.ok, false);
    assert.ok(vmRes.diagnostic.includes('PackageError:'), vmRes.diagnostic);
    assert.ok(vmRes.diagnostic.includes('Hint:'), vmRes.diagnostic);

    const missingFile = path.join(tmpDir, 'alpha.lx');
    fs.writeFileSync(missingFile, 'print("no package");\n', 'utf8');

    const fastMissing = spawnSync(LX_FAST, ['run', missingFile], { encoding: 'utf8' });
    assert.notEqual(fastMissing.status, 0);
    assert.ok(fastMissing.stderr.includes('PackageError:'), fastMissing.stderr);
    assert.ok(fastMissing.stderr.includes('package alpha;'), fastMissing.stderr);

    const vmMissing = runLityxInMemory(missingFile);
    assert.equal(vmMissing.ok, false);
    assert.ok(vmMissing.diagnostic.includes('PackageError:'), vmMissing.diagnostic);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('Syntax and NameError diagnostics include Python-style File, caret pointer, and Hint', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'lityx-diag-'));
  try {
    const semiFile = path.join(tmpDir, 'semi.lx');
    fs.writeFileSync(semiFile, 'package semi;\nint x = 10\nprint(x);\n', 'utf8');
    const fastSemi = spawnSync(LX_FAST, ['run', semiFile], { encoding: 'utf8' });
    assert.notEqual(fastSemi.status, 0);
    assert.ok(fastSemi.stderr.includes('SyntaxError:'), fastSemi.stderr);
    assert.ok(fastSemi.stderr.includes('^'), fastSemi.stderr);
    assert.ok(fastSemi.stderr.includes('Hint:'), fastSemi.stderr);

    const typoFile = path.join(tmpDir, 'typo.lx');
    fs.writeFileSync(typoFile, 'package typo;\nint count = 5;\nprint(coutn);\n', 'utf8');
    const fastTypo = spawnSync(LX_FAST, ['run', typoFile], { encoding: 'utf8' });
    assert.notEqual(fastTypo.status, 0);
    assert.ok(fastTypo.stderr.includes('NameError:'), fastTypo.stderr);
    assert.ok(fastTypo.stderr.includes('^^^^^'), fastTypo.stderr);
    assert.ok(fastTypo.stderr.includes("Did you mean 'count'?"), fastTypo.stderr);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('Native C++ lx-fast cold start executes under 30ms', () => {
  const t0 = performance.now();
  const out = execFileSync(LX_FAST, ['run', path.join(ROOT, 'examples/src/main/matematik.lx')], { encoding: 'utf8' });
  const elapsed = performance.now() - t0;
  assert.equal(out.trim(), '4');
  assert.ok(elapsed < 30, `Expected lx-fast < 30ms, got ${elapsed.toFixed(2)}ms`);
});

test('Rust compiler frontend implements PackageError, LxError, Dyn type, and all stdlib LLVM IR emitters', () => {
  const astRs = fs.readFileSync(path.join(ROOT, 'compiler/rust-frontend/src/ast.rs'), 'utf8');
  const semaRs = fs.readFileSync(path.join(ROOT, 'compiler/rust-frontend/src/sema.rs'), 'utf8');
  const tokenRs = fs.readFileSync(path.join(ROOT, 'compiler/rust-frontend/src/token.rs'), 'utf8');
  const parserRs = fs.readFileSync(path.join(ROOT, 'compiler/rust-frontend/src/parser.rs'), 'utf8');
  const llvmRs = fs.readFileSync(path.join(ROOT, 'compiler/rust-frontend/src/llvm_ir.rs'), 'utf8');
  const driverRs = fs.readFileSync(path.join(ROOT, 'compiler/rust-frontend/src/driver.rs'), 'utf8');

  assert.ok(astRs.includes('TypeExpr::Dyn'));
  assert.ok(semaRs.includes('PackageError'));
  assert.ok(semaRs.includes('find_closest_match'));
  assert.ok(semaRs.includes('"ligame"'));
  assert.ok(semaRs.includes('"http"'));
  assert.ok(semaRs.includes('"json"'));
  assert.ok(tokenRs.includes('StarStar'));
  assert.ok(tokenRs.includes('Hint:'));
  assert.ok(parserRs.includes('TryCatch'));
  assert.ok(llvmRs.includes('emit_ligame_call'));
  assert.ok(llvmRs.includes('emit_http_call'));
  assert.ok(llvmRs.includes('emit_json_call'));
  assert.ok(llvmRs.includes('emit_os_call'));
  assert.ok(driverRs.includes('lityx_stdlib.cpp'));
  assert.ok(driverRs.includes('-lgdi32'));
  assert.ok(parserRs.includes('TokenKind::Ident(name) => return Ok((name, span))'));
  assert.ok(semaRs.includes('let imported_programs = ctx.imported_programs.clone();'));

  const fastVmCpp = fs.readFileSync(path.join(ROOT, 'compiler/cpp-vm/lityx_fast_vm.cpp'), 'utf8');
  const stdlibCpp = fs.readFileSync(path.join(ROOT, 'compiler/cpp-runtime/src/lityx_stdlib.cpp'), 'utf8');
  assert.ok(fastVmCpp.includes('#define NOMINMAX'));
  assert.ok(fastVmCpp.includes('K_IN,'));
  assert.ok(fastVmCpp.includes('K_TRUE, K_FALSE,'));
  assert.ok(stdlibCpp.includes('#define NOMINMAX'));
});

