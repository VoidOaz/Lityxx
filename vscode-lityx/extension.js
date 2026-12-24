const vscode = require('vscode');
const path = require('path');
const fs = require('fs');
const os = require('os');
const { execFile } = require('child_process');
const { runLityxInMemory } = require('./bin/lx-vm');

let sharedTerminal = null;
let sharedFastPty = null;
let sharedFastTerminal = null;

function getTerminal(extensionPath) {
  if (sharedTerminal && sharedTerminal.exitStatus === undefined) {
    return sharedTerminal;
  }
  const binDir = path.join(extensionPath, 'bin');
  const sep = process.platform === 'win32' ? ';' : ':';
  sharedTerminal = vscode.window.createTerminal({
    name: 'Lityx Build',
    env: {
      PATH: `${binDir}${sep}${process.env.PATH || ''}`,
      LITYX_EXT_ROOT: extensionPath,
      LITYX_NODE_BIN: process.execPath
    }
  });
  return sharedTerminal;
}

function formatTerminalText(text) {
  return String(text).replace(/\r?\n/g, '\r\n');
}

function ensureFastTerminal() {
  if (sharedFastTerminal && sharedFastTerminal.exitStatus === undefined && sharedFastPty) {
    return { terminal: sharedFastTerminal, pty: sharedFastPty };
  }
  const writeEmitter = new vscode.EventEmitter();
  let isOpen = false;
  const pending = [];

  const pty = {
    onDidWrite: writeEmitter.event,
    open: () => {
      isOpen = true;
      while (pending.length > 0) {
        writeEmitter.fire(pending.shift());
      }
    },
    close: () => {
      isOpen = false;
      sharedFastPty = null;
      sharedFastTerminal = null;
    },
    emitText: (txt) => {
      const formatted = formatTerminalText(txt);
      if (isOpen) {
        writeEmitter.fire(formatted);
      } else {
        pending.push(formatted);
      }
    }
  };

  sharedFastPty = pty;
  sharedFastTerminal = vscode.window.createTerminal({ name: 'Lityx Run', pty });
  return { terminal: sharedFastTerminal, pty };
}

function isLiGame3DFile(targetPath) {
  try {
    const source = fs.readFileSync(targetPath, 'utf8');
    return /\bligame\s*\.\s*(?:begin_3d|end_3d|set_camera3d|set_camera3d_roll|look_at3d|cube3d|box3d|plane3d|floor_checker3d|sphere3d|cylinder3d|cone3d|pyramid3d|torus3d|terrain3d|grid3d|line3d|triangle3d|quad3d|cube_wire3d|axes3d|billboard3d|particle3d|mesh_new|tex_procedural|tex_load_bmp|draw_sky)\s*\(|\bffi\s*\.\s*load\s*\(/i.test(source);
  } catch {
    return false;
  }
}

function runLityxFile(context, targetPath) {
  if (isLiGame3DFile(targetPath)) {
    runLxCommand(context, `run-native ${quoteArg(targetPath)}`);
    return;
  }
  runFastInMemory(targetPath);
}

function runFastInMemory(targetPath) {
  const { terminal, pty } = ensureFastTerminal();
  terminal.show(true);

  if (!fs.existsSync(targetPath)) {
    pty.emitText(
      `  File "${targetPath}", line 0\nFileNotFoundError: cannot find '${targetPath}'\nHint: Check that the .lx file exists.\n\n`
    );
    return;
  }

  const result = runLityxInMemory(targetPath);
  if (result.output) {
    pty.emitText(result.output);
  }
  if (!result.ok && result.diagnostic) {
    pty.emitText(result.diagnostic + '\n');
  }
}

function ensureNativeFastVmInBackground(extensionPath) {
  const cppVmSrc = path.join(extensionPath, 'compiler', 'cpp-vm', 'lityx_fast_vm.cpp');
  if (!fs.existsSync(cppVmSrc)) return;

  const homeDir = process.env.USERPROFILE || process.env.HOME || os.homedir();
  const lxHome = path.join(homeDir, '.lityx');
  const binDir = path.join(lxHome, 'bin');
  const exeName = process.platform === 'win32' ? 'lx-fast.exe' : 'lx-fast';
  const outBin = path.join(binDir, exeName);
  const cppRuntimeInc = path.join(extensionPath, 'compiler', 'cpp-runtime', 'include');
  const revFile = path.join(lxHome, '.fast_rev');
  const targetRev = '20.2.14-lai1';
  try {
    if (fs.existsSync(outBin) && fs.existsSync(revFile) && fs.readFileSync(revFile, 'utf8').trim() === targetRev) {
      return;
    }
  } catch {
    // Rebuild on read error
  }

  const tryCompile = (compilers, idx) => {
    if (idx >= compilers.length) return;
    const cc = compilers[idx];
    execFile(cc, ['--version'], { windowsHide: true }, (probeErr) => {
      if (probeErr) {
        tryCompile(compilers, idx + 1);
        return;
      }
      try {
        fs.mkdirSync(binDir, { recursive: true });
      } catch {
        return;
      }
      const platFlags = process.platform === 'win32'
        ? ['-DNOMINMAX', '-D_CRT_SECURE_NO_WARNINGS', '-lgdi32', '-luser32', '-lws2_32', '-lshell32', '-ladvapi32']
        : ['-lpthread', '-ldl'];
      execFile(
        cc,
        ['-std=c++17', '-O3', '-funroll-loops', '-I', cppRuntimeInc, cppVmSrc, '-o', outBin, ...platFlags],
        { windowsHide: true, timeout: 180000 },
        (err) => {
          if (!err) {
            try {
              fs.writeFileSync(revFile, `${targetRev}\n`, 'utf8');
            } catch {
              // Non-fatal
            }
          }
        }
      );
    });
  };

  tryCompile(['clang++', 'g++'], 0);
}

function resolveTargetFile(uri) {
  if (uri && uri.fsPath) {
    return uri.fsPath;
  }
  const editor = vscode.window.activeTextEditor;
  if (editor && editor.document && editor.document.fileName.endsWith('.lx')) {
    return editor.document.fileName;
  }
  return null;
}

function resolveNamedLxFile(name) {
  const normalized = name.endsWith('.lx') ? name : `${name}.lx`;
  if (path.isAbsolute(normalized) || fs.existsSync(normalized)) {
    return normalized;
  }
  const folders = vscode.workspace.workspaceFolders || [];
  for (const folder of folders) {
    const direct = path.join(folder.uri.fsPath, normalized);
    if (fs.existsSync(direct)) return direct;
    const inSrc = path.join(folder.uri.fsPath, 'src', 'main', normalized);
    if (fs.existsSync(inSrc)) return inSrc;
  }
  return normalized;
}

function quoteArg(p) {
  if (process.platform === 'win32') {
    return `"${p.replace(/"/g, '\\"')}"`;
  }
  return `'${p.replace(/'/g, "'\\''")}'`;
}

function runLxCommand(context, args) {
  const terminal = getTerminal(context.extensionPath);
  terminal.show(true);
  terminal.sendText(`lx ${args}`, true);
}

function activate(context) {
  const binDir = path.join(context.extensionPath, 'bin');
  const sep = process.platform === 'win32' ? ';' : ':';

  context.environmentVariableCollection.prepend('PATH', `${binDir}${sep}`);
  context.environmentVariableCollection.replace('LITYX_EXT_ROOT', context.extensionPath);
  context.environmentVariableCollection.replace('LITYX_NODE_BIN', process.execPath);

  const lxBin = path.join(binDir, 'lx');
  const bundledCompiler = path.join(binDir, process.platform === 'win32' ? 'lx-native.exe' : 'lx-native');
  if (fs.existsSync(bundledCompiler)) {
    context.environmentVariableCollection.replace('LITYX_COMPILER', bundledCompiler);
  }
  try {
    if (fs.existsSync(lxBin)) {
      fs.chmodSync(lxBin, 0o755);
    }
    const nativeBin = path.join(binDir, 'lx-native');
    if (fs.existsSync(nativeBin)) {
      fs.chmodSync(nativeBin, 0o755);
    }
  } catch {
    // Non-fatal on Windows or read-only mounts
  }

  ensureNativeFastVmInBackground(context.extensionPath);

  context.subscriptions.push(
    vscode.commands.registerCommand('lityx.enableIcons', async () => {
      await vscode.workspace
        .getConfiguration('workbench')
        .update('iconTheme', 'lityx-icons', vscode.ConfigurationTarget.Global);
      vscode.window.showInformationMessage('Lityx .lx file icon enabled (other files/folders are not overridden).');
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand('lityx.runFile', async (uri) => {
      const target = resolveTargetFile(uri);
      if (!target) {
        vscode.window.showWarningMessage('Open or select a .lx file to run.');
        return;
      }
      const editor = vscode.window.activeTextEditor;
      if (editor && editor.document.fileName === target && editor.document.isDirty) {
        await editor.document.save();
      }
      runLityxFile(context, target);
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand('lityx.runByName', async () => {
      const name = await vscode.window.showInputBox({
        prompt: 'Enter Lityx file or class name (e.g. matematik.lx)',
        placeHolder: 'sinifismi.lx'
      });
      if (!name) return;
      runLityxFile(context, resolveNamedLxFile(name));
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand('lityx.buildFile', async (uri) => {
      const target = resolveTargetFile(uri);
      if (!target) return;
      runLxCommand(context, `build ${quoteArg(target)}`);
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand('lityx.emitLlvm', async (uri) => {
      const target = resolveTargetFile(uri);
      if (!target) return;
      runLxCommand(context, `build ${quoteArg(target)} --emit-llvm`);
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand('lityx.checkFile', async (uri) => {
      const target = resolveTargetFile(uri);
      if (!target) return;
      runLxCommand(context, `check ${quoteArg(target)}`);
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand('lityx.buildToolchain', () => {
      runLxCommand(context, 'setup');
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand('lityx.newFile', async () => {
      const name = await vscode.window.showInputBox({
        prompt: 'New Lityx class file name',
        placeHolder: 'main.lx'
      });
      if (!name) return;
      const fileName = name.endsWith('.lx') ? name : `${name}.lx`;
      const folders = vscode.workspace.workspaceFolders;
      const classStem = path.basename(fileName, '.lx');
      if (!folders || folders.length === 0) {
        const doc = await vscode.workspace.openTextDocument({
          language: 'lityx',
          content: `package ${classStem};\n\nimport math;\n\nprint("Hello Lityx!");\n`
        });
        await vscode.window.showTextDocument(doc);
        return;
      }
      const targetUri = vscode.Uri.joinPath(folders[0].uri, fileName);
      const boilerplate = Buffer.from(
        `package src.main.${classStem};\n\nimport math;\n\nprint("Hello from ${classStem}!");\n`,
        'utf8'
      );
      await vscode.workspace.fs.writeFile(targetUri, boilerplate);
      const doc = await vscode.workspace.openTextDocument(targetUri);
      await vscode.window.showTextDocument(doc);
    })
  );

  context.subscriptions.push(
    vscode.languages.registerCompletionItemProvider(
      'lityx',
      {
        provideCompletionItems(document, position) {
          const linePrefix = document
            .lineAt(position)
            .text.slice(0, position.character);

          if (linePrefix.endsWith('math.')) {
            return [
              'add', 'sub', 'mul', 'div', 'mod', 'pow', 'sqrt', 'hypot',
              'abs', 'min', 'max', 'clamp', 'sin', 'cos', 'tan',
              'log', 'exp', 'floor', 'ceil', 'round', 'rand', 'rand_int',
              'PI', 'E'
            ].map((fn) => {
              const item = new vscode.CompletionItem(
                fn,
                fn === 'PI' || fn === 'E'
                  ? vscode.CompletionItemKind.Constant
                  : vscode.CompletionItemKind.Method
              );
              item.detail = `math.${fn} (Lityx C++ native math)`;
              return item;
            });
          }

          if (linePrefix.endsWith('io.')) {
            return ['read_file', 'write_file', 'exists', 'input'].map((fn) => {
              const item = new vscode.CompletionItem(fn, vscode.CompletionItemKind.Method);
              item.detail = `io.${fn} (Lityx C++ native I/O)`;
              return item;
            });
          }

          if (linePrefix.endsWith('gc.')) {
            return ['collect', 'stats', 'report', 'live_count', 'bytes', 'peak_bytes', 'total_freed', 'collections', 'pause', 'resume', 'is_paused', 'set_threshold'].map((fn) => {
              const item = new vscode.CompletionItem(fn, vscode.CompletionItemKind.Method);
              item.detail = `gc.${fn}() (Lityx Mark-and-Sweep GC)`;
              return item;
            });
          }

          if (linePrefix.endsWith('sys.')) {
            return ['clock', 'sleep', 'exit'].map((fn) => {
              const item = new vscode.CompletionItem(fn, vscode.CompletionItemKind.Method);
              item.detail = `sys.${fn}() (Lityx C++ native system)`;
              return item;
            });
          }

          const moduleCompletions = {
            'lai.': { label: 'Lityx LAI Neural AI Engine', items: ['train', 'train_auto', 'devices', 'inspect', 'ask', 'ask_deep', 'test_ui'] },
            'random.': { label: 'Lityx random', items: ['seed', 'int', 'float', 'range', 'bool', 'chance', 'uuid', 'choice', 'shuffle'] },
            'time.': { label: 'Lityx time', items: ['now', 'unix', 'mono_ns', 'mono_ms', 'sleep', 'iso', 'format'] },
            'os.': { label: 'Lityx OS & filesystem', items: ['name', 'arch', 'cpu_count', 'memory_mb', 'hostname', 'user', 'cwd', 'env', 'set_env', 'pid', 'read_file', 'write_file', 'append_file', 'exists', 'is_dir', 'is_file', 'file_size', 'mkdir', 'remove', 'list_dir', 'exec', 'exec_code'] },
            'json.': { label: 'Lityx RFC-8259 JSON', items: ['parse', 'stringify', 'pretty', 'valid'] },
            'http.': { label: 'Lityx HTTP/1.1 sockets', items: ['get', 'post', 'request', 'download', 'serve_once', 'url_encode', 'url_decode'] },
            'ligame.': {
              label: 'LiGame 2D/3D game engine',
              items: [
                'init', 'set_headless', 'set_title', 'set_cursor', 'limit_fps', 'is_open',
                'clear', 'pixel', 'rect', 'rect_alpha', 'rect_outline', 'rounded_rect', 'gradient_rect',
                'circle', 'circle_outline', 'ellipse', 'triangle', 'line', 'line_thick',
                'bar', 'panel', 'text', 'text_scaled', 'text_center',
                'begin_3d', 'end_3d', 'set_camera3d', 'set_camera3d_roll', 'look_at3d', 'camera_move', 'camera_rotate',
                'camera_x', 'camera_y', 'camera_z', 'camera_yaw', 'camera_pitch',
                'set_fov', 'set_clip_planes', 'set_backface_cull', 'set_wireframe',
                'set_aa', 'set_shadows', 'set_shadow_res', 'set_bloom', 'set_tonemap', 'set_material',
                'tex_new', 'tex_free', 'tex_set_pixel', 'tex_load_bmp', 'tex_procedural', 'bind_texture',
                'set_ambient_light', 'set_light_dir', 'add_point_light', 'clear_lights',
                'set_fog', 'set_sky_gradient', 'draw_sky',
                'cube3d', 'box3d', 'plane3d', 'floor_checker3d', 'sphere3d', 'cylinder3d', 'cone3d',
                'pyramid3d', 'torus3d', 'terrain3d', 'grid3d', 'line3d', 'triangle3d', 'quad3d',
                'cube_wire3d', 'axes3d', 'billboard3d', 'particle3d',
                'mesh_new', 'mesh_clear', 'mesh_add_tri', 'mesh_add_tri_uv', 'mesh_recompute_normals', 'mesh_draw',
                'dist3d', 'collide_aabb3d', 'collide_sphere3d', 'ray_sphere_hit',
                'project_x3d', 'project_y3d', 'triangle_count',
                'present', 'close', 'save_frame',
                'key_down', 'key_pressed', 'key_released', 'mock_key',
                'mouse_x', 'mouse_y', 'mouse_dx', 'mouse_dy', 'mouse_wheel', 'mouse_down',
                'collide_rect', 'collide_point_rect', 'collide_circle',
                'fps', 'delta', 'time_elapsed', 'frame_count', 'width', 'height'
              ]
            },
            'crypto.': { label: 'Lityx crypto', items: ['sha256', 'b64_encode', 'b64_decode', 'hex_encode'] },
            'path.': { label: 'Lityx path', items: ['join', 'basename', 'dirname', 'ext'] },
            'tr.': { label: 'Lityx Turkish UTF-8 locale', items: ['upper', 'lower', 'title', 'fold', 'slug', 'compare', 'is_vowel', 'count_vowels', 'word_count', 'number_to_words'] },
            'vec.': { label: 'Lityx 2D/3D vector math', items: ['len3', 'dist3', 'dot3', 'lerp', 'clamp', 'smoothstep', 'remap', 'deg', 'rad', 'angle2d'] },
            'color.': { label: 'Lityx RGB/HSL/Hex color', items: ['rgb_hex', 'hex_r', 'hex_g', 'hex_b', 'lerp_r', 'lerp_g', 'lerp_b', 'hsl_r', 'hsl_g', 'hsl_b', 'luma'] },
            'timer.': { label: 'Lityx precision timer', items: ['now_ms', 'now_us', 'since_ms', 'format_ms', 'fps_from_ms'] },
            'ffi.': {
              label: 'Lityx C ABI FFI',
              items: [
                'load', 'close', 'has',
                'call_i64_0', 'call_i64_1', 'call_i64_2', 'call_i64_3',
                'call_f64_0', 'call_f64_1', 'call_f64_2', 'call_f64_3',
                'call_str_0', 'call_str_1'
              ]
            },
          };
          for (const [prefix, cfg] of Object.entries(moduleCompletions)) {
            if (linePrefix.endsWith(prefix)) {
              return cfg.items.map((fn) => {
                const item = new vscode.CompletionItem(fn, vscode.CompletionItemKind.Method);
                item.detail = `${prefix}${fn}() (${cfg.label})`;
                return item;
              });
            }
          }

          const keywords = [
            'package', 'import', 'export', 'fn', 'class', 'enum', 'match', 'case', 'default',
            'try', 'catch', 'throw', 'return', 'if', 'else', 'while', 'for', 'in',
            'break', 'continue', 'new', 'this', 'int', 'float', 'str', 'bool', 'void',
            'var', 'dyn', 'map', 'const', 'print', 'println', 'input', 'len', 'to_str', 'to_int',
            'to_float', 'assert', 'math', 'io', 'gc', 'sys', 'random', 'time', 'os',
            'json', 'http', 'ligame', 'crypto', 'path', 'ffi', 'tr', 'vec', 'color', 'timer',
            'char_len', 'byte_len', 'is_empty', 'title', 'capitalize', 'reverse', 'slugify', 'pad_left', 'pad_right'
          ];
          return keywords.map(
            (kw) => new vscode.CompletionItem(kw, vscode.CompletionItemKind.Keyword)
          );
        }
      },
      '.'
    )
  );
}

function deactivate() {
  if (sharedTerminal) {
    sharedTerminal.dispose();
    sharedTerminal = null;
  }
  if (sharedFastTerminal) {
    sharedFastTerminal.dispose();
    sharedFastTerminal = null;
  }
}

module.exports = { activate, deactivate };
