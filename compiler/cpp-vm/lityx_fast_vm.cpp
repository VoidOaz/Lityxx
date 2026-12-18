// Lityx Native Fast-VM (C++17) — Sub-10ms cold start execution for `lx run`
// Implements Lityx's own Lexer, Parser, Package Validator, Python-style Diagnostics,
// Mark-and-Sweep GC tracking, and Direct AST Evaluator.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <process.h>
#ifdef IN
#undef IN
#endif
#ifdef OUT
#undef OUT
#endif
#ifdef CONST
#undef CONST
#endif
#ifdef ERROR
#undef ERROR
#endif
#ifdef DELETE
#undef DELETE
#endif
#ifdef VOID
#undef VOID
#endif
#ifdef NEAR
#undef NEAR
#endif
#ifdef FAR
#undef FAR
#endif
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace lx {

struct LxDiagnostic : public std::runtime_error {
  std::string kind;
  std::string file;
  int line;
  int col;
  int span_len;
  std::string hint;
  LxDiagnostic(std::string k, std::string msg, std::string f, int l, int c,
               int slen = 1, std::string h = "")
      : std::runtime_error(std::move(msg)),
        kind(std::move(k)),
        file(std::move(f)),
        line(l),
        col(c),
        span_len(std::max(1, slen)),
        hint(std::move(h)) {}
};

static std::string get_line_text(const std::string& src, int target_line) {
  int cur = 1;
  size_t start = 0;
  for (size_t i = 0; i <= src.size(); ++i) {
    if (i == src.size() || src[i] == '\n') {
      if (cur == target_line) {
        std::string s = src.substr(start, i - start);
        if (!s.empty() && s.back() == '\r') s.pop_back();
        return s;
      }
      cur++;
      start = i + 1;
    }
  }
  return "";
}

static void print_diagnostic(const LxDiagnostic& err, const std::string& src) {
  std::cerr << "  File \"" << err.file << "\", line " << err.line << "\n";
  if (err.line > 0 && !src.empty()) {
    std::string line_txt = get_line_text(src, err.line);
    if (!line_txt.empty()) {
      std::cerr << "    " << line_txt << "\n";
      std::cerr << "    " << std::string(std::max(0, err.col - 1), ' ')
                << std::string(err.span_len, '^') << "\n";
    }
  }
  std::cerr << err.kind << ": " << err.what() << "\n";
  if (!err.hint.empty()) {
    std::cerr << "Hint: " << err.hint << "\n";
  }
}

static int edit_distance(const std::string& a, const std::string& b) {
  std::vector<std::vector<int>> dp(a.size() + 1, std::vector<int>(b.size() + 1));
  for (size_t i = 0; i <= a.size(); ++i) dp[i][0] = static_cast<int>(i);
  for (size_t j = 0; j <= b.size(); ++j) dp[0][j] = static_cast<int>(j);
  for (size_t i = 1; i <= a.size(); ++i) {
    for (size_t j = 1; j <= b.size(); ++j) {
      int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
      dp[i][j] = std::min({dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost});
    }
  }
  return dp[a.size()][b.size()];
}

struct FastGameFB {
  int width = 640, height = 480;
  std::string title = "Lityx 2D";
  std::vector<uint8_t> rgb;
  bool initialized = false, open = false, headless = false, cursor_visible = true;
  int target_fps = 0;
  int64_t frame_count = 0;
  int64_t mouse_x = 0, mouse_y = 0;
  bool mouse_left = false, mouse_right = false;
  double last_delta = 0.016, current_fps = 60.0;
  std::chrono::steady_clock::time_point last_tp;
  std::map<std::string, bool> mock_keys;
#ifdef _WIN32
  HWND hwnd = nullptr;
  std::vector<uint8_t> bgra;
#endif
};

#ifdef _WIN32
static LRESULT CALLBACK lx_fast_win_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
  if (msg == WM_NCCREATE) {
    auto* cs = reinterpret_cast<CREATESTRUCTA*>(lp);
    if (cs) {
      SetWindowLongPtrA(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
    }
    return DefWindowProcA(hwnd, msg, wp, lp);
  }
  auto* g = reinterpret_cast<FastGameFB*>(GetWindowLongPtrA(hwnd, GWLP_USERDATA));
  switch (msg) {
    case WM_CLOSE:
      if (g) {
        g->open = false;
        g->hwnd = nullptr;
      }
      DestroyWindow(hwnd);
      return 0;
    case WM_DESTROY:
      if (g) {
        g->open = false;
        g->hwnd = nullptr;
      }
      PostQuitMessage(0);
      return 0;
    case WM_ERASEBKGND:
      return 1;
    case WM_GETMINMAXINFO: {
      auto* mmi = reinterpret_cast<MINMAXINFO*>(lp);
      if (mmi) {
        mmi->ptMinTrackSize.x = 320;
        mmi->ptMinTrackSize.y = 240;
      }
      return 0;
    }
    case WM_SETCURSOR:
      if (LOWORD(lp) == HTCLIENT) {
        bool vis = g ? g->cursor_visible : true;
        SetCursor(vis ? LoadCursorA(nullptr, IDC_ARROW) : nullptr);
        return TRUE;
      }
      break;
    case WM_MOUSEMOVE:
      if (g) {
        RECT cr{};
        int cw = g->width > 0 ? g->width : 1;
        int ch = g->height > 0 ? g->height : 1;
        if (GetClientRect(hwnd, &cr)) {
          cw = std::max<int>(1, static_cast<int>(cr.right - cr.left));
          ch = std::max<int>(1, static_cast<int>(cr.bottom - cr.top));
        }
        int cx = static_cast<int>(static_cast<int16_t>(LOWORD(lp)));
        int cy = static_cast<int>(static_cast<int16_t>(HIWORD(lp)));
        g->mouse_x = std::clamp<int64_t>((static_cast<int64_t>(cx) * g->width) / cw, 0, g->width - 1);
        g->mouse_y = std::clamp<int64_t>((static_cast<int64_t>(cy) * g->height) / ch, 0, g->height - 1);
      }
      return 0;
    case WM_LBUTTONDOWN:
      if (g) g->mouse_left = true;
      return 0;
    case WM_LBUTTONUP:
      if (g) g->mouse_left = false;
      return 0;
    case WM_RBUTTONDOWN:
      if (g) g->mouse_right = true;
      return 0;
    case WM_RBUTTONUP:
      if (g) g->mouse_right = false;
      return 0;
    case WM_KILLFOCUS:
      if (g) {
        g->mouse_left = false;
        g->mouse_right = false;
      }
      return 0;
    default:
      break;
  }
  return DefWindowProcA(hwnd, msg, wp, lp);
}
#endif

// ---- Lexer ----
enum class Tok {
  K_PACKAGE, K_IMPORT, K_FN, K_CLASS, K_ENUM, K_MATCH, K_CASE, K_DEFAULT,
  K_TRY, K_CATCH, K_THROW, K_RETURN, K_IF, K_ELSE, K_WHILE, K_FOR, K_IN, K_BREAK, K_CONTINUE,
  K_NEW, K_THIS, K_TRUE, K_FALSE, K_NULL_KW, K_VAR, K_CONST,
  K_TY_INT, K_TY_FLOAT, K_TY_STR, K_TY_BOOL, K_TY_VOID,
  K_IDENT, K_INT, K_FLOAT, K_STR,
  K_PLUS, K_MINUS, K_STAR, K_SLASH, K_PERCENT, K_POW,
  K_ASSIGN, K_PLUS_EQ, K_MINUS_EQ, K_STAR_EQ, K_SLASH_EQ, K_MOD_EQ, K_INC, K_DEC,
  K_EQ, K_NEQ, K_LT, K_LTE, K_GT, K_GTE, K_AND, K_OR, K_BANG, K_ARROW, K_DOTDOT, K_QUESTION,
  K_LPAREN, K_RPAREN, K_LBRACE, K_RBRACE, K_LBRACK, K_RBRACK, K_COMMA, K_DOT, K_SEMI, K_COLON,
  K_END
};

struct Token {
  Tok type;
  std::string text;
  int64_t ival = 0;
  double fval = 0.0;
  int line = 1;
  int col = 1;
};

static std::vector<Token> tokenize(const std::string& src, const std::string& file) {
  std::vector<Token> out;
  size_t i = 0;
  int line = 1, col = 1;
  auto peek = [&](size_t off = 0) -> char {
    return (i + off < src.size()) ? src[i + off] : '\0';
  };
  auto adv = [&]() -> char {
    char c = src[i++];
    if (c == '\n') { line++; col = 1; } else { col++; }
    return c;
  };

  while (i < src.size()) {
    char c = peek();
    if (std::isspace(static_cast<unsigned char>(c))) { adv(); continue; }
    if (c == '/' && peek(1) == '/') {
      while (i < src.size() && peek() != '\n') adv();
      continue;
    }
    if (c == '/' && peek(1) == '*') {
      int sl = line, sc = col;
      adv(); adv();
      bool closed = false;
      while (i < src.size()) {
        if (peek() == '*' && peek(1) == '/') { adv(); adv(); closed = true; break; }
        adv();
      }
      if (!closed) throw LxDiagnostic("SyntaxError", "unterminated block comment", file, sl, sc, 2, "Add '*/' to close the comment.");
      continue;
    }
    int sl = line, sc = col;
    if (c == '"') {
      adv();
      std::string s;
      bool closed = false;
      while (i < src.size()) {
        char ch = adv();
        if (ch == '"') { closed = true; break; }
        if (ch == '\\') {
          if (i >= src.size()) throw LxDiagnostic("SyntaxError", "unterminated string escape", file, sl, sc, 1, "Close the string with '\"'.");
          char esc = adv();
          if (esc == 'n') s.push_back('\n');
          else if (esc == 'r') s.push_back('\r');
          else if (esc == 't') s.push_back('\t');
          else if (esc == '\\') s.push_back('\\');
          else if (esc == '"') s.push_back('"');
          else if (esc == '0') s.push_back('\0');
          else throw LxDiagnostic("SyntaxError", std::string("unknown escape sequence '\\") + esc + "'", file, line, col - 1, 2);
        } else if (ch == '\n') {
          throw LxDiagnostic("SyntaxError", "unterminated string literal", file, sl, sc, 1, "You might have forgotten a closing '\"' quote.");
        } else {
          s.push_back(ch);
        }
      }
      if (!closed) throw LxDiagnostic("SyntaxError", "unterminated string literal", file, sl, sc, 1, "You might have forgotten a closing '\"' quote.");
      Token t{Tok::K_STR, s, 0, 0.0, sl, sc};
      out.push_back(std::move(t));
      continue;
    }
    if (std::isdigit(static_cast<unsigned char>(c))) {
      if (c == '0' && (peek(1) == 'x' || peek(1) == 'X')) {
        adv(); adv();
        std::string hx;
        while (std::isxdigit(static_cast<unsigned char>(peek()))) hx.push_back(adv());
        if (hx.empty()) throw LxDiagnostic("SyntaxError", "invalid hex literal", file, sl, sc, 2);
        out.push_back(Token{Tok::K_INT, "0x" + hx, std::stoll(hx, nullptr, 16), 0.0, sl, sc});
        continue;
      }
      std::string num;
      bool is_f = false;
      while (i < src.size()) {
        if (std::isdigit(static_cast<unsigned char>(peek()))) num.push_back(adv());
        else if (peek() == '.' && !is_f && std::isdigit(static_cast<unsigned char>(peek(1)))) {
          is_f = true;
          num.push_back(adv());
        } else break;
      }
      if (is_f) out.push_back(Token{Tok::K_FLOAT, num, 0, std::stod(num), sl, sc});
      else out.push_back(Token{Tok::K_INT, num, std::stoll(num), 0.0, sl, sc});
      continue;
    }
    if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
      std::string w;
      while (std::isalnum(static_cast<unsigned char>(peek())) || peek() == '_') w.push_back(adv());
      Tok k = Tok::K_IDENT;
      if (w == "package") k = Tok::K_PACKAGE;
      else if (w == "import") k = Tok::K_IMPORT;
      else if (w == "fn") k = Tok::K_FN;
      else if (w == "class") k = Tok::K_CLASS;
      else if (w == "enum") k = Tok::K_ENUM;
      else if (w == "match") k = Tok::K_MATCH;
      else if (w == "case") k = Tok::K_CASE;
      else if (w == "default") k = Tok::K_DEFAULT;
      else if (w == "try") k = Tok::K_TRY;
      else if (w == "catch") k = Tok::K_CATCH;
      else if (w == "throw") k = Tok::K_THROW;
      else if (w == "return") k = Tok::K_RETURN;
      else if (w == "if") k = Tok::K_IF;
      else if (w == "else") k = Tok::K_ELSE;
      else if (w == "while") k = Tok::K_WHILE;
      else if (w == "for") k = Tok::K_FOR;
      else if (w == "in") k = Tok::K_IN;
      else if (w == "break") k = Tok::K_BREAK;
      else if (w == "continue") k = Tok::K_CONTINUE;
      else if (w == "new") k = Tok::K_NEW;
      else if (w == "this") k = Tok::K_THIS;
      else if (w == "true") k = Tok::K_TRUE;
      else if (w == "false") k = Tok::K_FALSE;
      else if (w == "null") k = Tok::K_NULL_KW;
      else if (w == "var") k = Tok::K_VAR;
      else if (w == "const") k = Tok::K_CONST;
      else if (w == "int") k = Tok::K_TY_INT;
      else if (w == "float") k = Tok::K_TY_FLOAT;
      else if (w == "str") k = Tok::K_TY_STR;
      else if (w == "bool") k = Tok::K_TY_BOOL;
      else if (w == "void") k = Tok::K_TY_VOID;
      out.push_back(Token{k, w, 0, 0.0, sl, sc});
      continue;
    }

    char n = peek(1);
    std::string two{c, n};
    if (two == "**") { adv(); adv(); out.push_back({Tok::K_POW, two, 0, 0, sl, sc}); continue; }
    if (two == "+=") { adv(); adv(); out.push_back({Tok::K_PLUS_EQ, two, 0, 0, sl, sc}); continue; }
    if (two == "-=") { adv(); adv(); out.push_back({Tok::K_MINUS_EQ, two, 0, 0, sl, sc}); continue; }
    if (two == "*=") { adv(); adv(); out.push_back({Tok::K_STAR_EQ, two, 0, 0, sl, sc}); continue; }
    if (two == "/=") { adv(); adv(); out.push_back({Tok::K_SLASH_EQ, two, 0, 0, sl, sc}); continue; }
    if (two == "%=") { adv(); adv(); out.push_back({Tok::K_MOD_EQ, two, 0, 0, sl, sc}); continue; }
    if (two == "++") { adv(); adv(); out.push_back({Tok::K_INC, two, 0, 0, sl, sc}); continue; }
    if (two == "--") { adv(); adv(); out.push_back({Tok::K_DEC, two, 0, 0, sl, sc}); continue; }
    if (two == "==") { adv(); adv(); out.push_back({Tok::K_EQ, two, 0, 0, sl, sc}); continue; }
    if (two == "!=") { adv(); adv(); out.push_back({Tok::K_NEQ, two, 0, 0, sl, sc}); continue; }
    if (two == "<=") { adv(); adv(); out.push_back({Tok::K_LTE, two, 0, 0, sl, sc}); continue; }
    if (two == ">=") { adv(); adv(); out.push_back({Tok::K_GTE, two, 0, 0, sl, sc}); continue; }
    if (two == "&&") { adv(); adv(); out.push_back({Tok::K_AND, two, 0, 0, sl, sc}); continue; }
    if (two == "||") { adv(); adv(); out.push_back({Tok::K_OR, two, 0, 0, sl, sc}); continue; }
    if (two == "->") { adv(); adv(); out.push_back({Tok::K_ARROW, two, 0, 0, sl, sc}); continue; }
    if (two == "..") { adv(); adv(); out.push_back({Tok::K_DOTDOT, two, 0, 0, sl, sc}); continue; }

    adv();
    Tok single = Tok::K_END;
    switch (c) {
      case '+': single = Tok::K_PLUS; break;
      case '-': single = Tok::K_MINUS; break;
      case '*': single = Tok::K_STAR; break;
      case '/': single = Tok::K_SLASH; break;
      case '%': single = Tok::K_PERCENT; break;
      case '=': single = Tok::K_ASSIGN; break;
      case '<': single = Tok::K_LT; break;
      case '>': single = Tok::K_GT; break;
      case '!': single = Tok::K_BANG; break;
      case '?': single = Tok::K_QUESTION; break;
      case '(': single = Tok::K_LPAREN; break;
      case ')': single = Tok::K_RPAREN; break;
      case '{': single = Tok::K_LBRACE; break;
      case '}': single = Tok::K_RBRACE; break;
      case '[': single = Tok::K_LBRACK; break;
      case ']': single = Tok::K_RBRACK; break;
      case ',': single = Tok::K_COMMA; break;
      case '.': single = Tok::K_DOT; break;
      case ';': single = Tok::K_SEMI; break;
      case ':': single = Tok::K_COLON; break;
      default:
        throw LxDiagnostic("SyntaxError", std::string("unexpected character '") + c + "'", file, sl, sc, 1);
    }
    out.push_back(Token{single, std::string(1, c), 0, 0.0, sl, sc});
  }
  out.push_back(Token{Tok::K_END, "", 0, 0.0, line, col});
  return out;
}

// ---- AST ----
struct Expr;
struct Stmt;
using ExprPtr = std::shared_ptr<Expr>;
using StmtPtr = std::shared_ptr<Stmt>;

struct Expr {
  enum Kind { LIT_INT, LIT_FLOAT, LIT_STR, LIT_BOOL, LIT_NULL, IDENT, THIS, ARRAY, MAP, INDEX, MEMBER, CALL, NEW, UNARY, BIN, TERNARY };
  Kind kind;
  int line = 1, col = 1;
  int64_t ival = 0;
  double fval = 0.0;
  std::string sval;
  bool bval = false;
  Tok op = Tok::K_END;
  ExprPtr a, b, c;
  std::vector<ExprPtr> list;
  std::vector<std::pair<ExprPtr, ExprPtr>> entries;
};

struct MatchCase { ExprPtr pat; std::vector<StmtPtr> body; };

struct Stmt {
  enum Kind { VAR_DECL, ASSIGN, RETURN, IF, MATCH, WHILE, FOR, FOR_RANGE, FOR_IN, TRY, THROW, BREAK, CONTINUE, EXPR_STMT };
  Kind kind;
  int line = 1, col = 1;
  std::string name;
  std::string type_name;
  bool is_const = false;
  Tok op = Tok::K_ASSIGN;
  ExprPtr expr, expr2, expr3;
  StmtPtr init_stmt, step_stmt;
  std::vector<StmtPtr> body, else_body;
  std::vector<MatchCase> cases;
};

struct FnDecl { std::string name; std::vector<std::string> params; std::vector<StmtPtr> body; };
struct ClassDecl { std::string name; std::vector<std::string> fields; std::map<std::string, FnDecl> methods; };
struct EnumDecl { std::string name; std::vector<std::string> variants; };

struct Program {
  std::vector<std::string> package_path;
  int pkg_line = 1, pkg_col = 1;
  std::vector<std::vector<std::string>> imports;
  std::vector<EnumDecl> enums;
  std::vector<FnDecl> functions;
  std::vector<ClassDecl> classes;
  std::vector<StmtPtr> top_stmts;
};

class Parser {
  const std::vector<Token>& toks;
  const std::string& file;
  size_t pos = 0;

  const Token& peek(size_t off = 0) const {
    return toks[std::min(pos + off, toks.size() - 1)];
  }
  const Token& adv() {
    const Token& t = peek();
    if (t.type != Tok::K_END) pos++;
    return t;
  }
  bool check(Tok k) const { return peek().type == k; }

  const Token& expect(Tok k, const std::string& msg, const std::string& hint = "") {
    if (check(k)) return adv();
    const Token& t = peek();
    std::string h = hint;
    if (h.empty() && k == Tok::K_SEMI) {
      int prev_line = pos > 0 ? toks[pos - 1].line : t.line;
      h = "You might have forgotten a semicolon ';' on line " + std::to_string(prev_line) + ".";
    }
    throw LxDiagnostic("SyntaxError", "expected " + msg + ", found '" + (t.text.empty() ? "EOF" : t.text) + "'",
                       file, t.line, t.col, static_cast<int>(t.text.size()), h);
  }

  std::string expect_ident(const std::string& what) {
    const Token& t = adv();
    if (t.type == Tok::K_IDENT) return t.text;
    throw LxDiagnostic("SyntaxError", "expected " + what + ", found '" + t.text + "'",
                       file, t.line, t.col, static_cast<int>(t.text.size()));
  }

  std::string expect_member_name() {
    const Token& t = adv();
    if (t.type == Tok::K_IDENT) return t.text;
    if (!t.text.empty() && (std::isalpha(static_cast<unsigned char>(t.text[0])) || t.text[0] == '_')) {
      return t.text;
    }
    throw LxDiagnostic("SyntaxError", "expected member name, found '" + t.text + "'",
                       file, t.line, t.col, static_cast<int>(t.text.size()));
  }

  std::vector<std::string> parse_dotted(int& end_col) {
    std::vector<std::string> parts;
    parts.push_back(expect_ident("identifier"));
    end_col = toks[pos - 1].col + static_cast<int>(toks[pos - 1].text.size());
    while (check(Tok::K_DOT)) {
      adv();
      parts.push_back(expect_ident("segment"));
      end_col = toks[pos - 1].col + static_cast<int>(toks[pos - 1].text.size());
    }
    return parts;
  }

  bool starts_type() const {
    Tok k = peek().type;
    if (k == Tok::K_TY_INT || k == Tok::K_TY_FLOAT || k == Tok::K_TY_STR || k == Tok::K_TY_BOOL || k == Tok::K_TY_VOID || k == Tok::K_VAR)
      return true;
    if (k == Tok::K_IDENT) {
      Tok n = peek(1).type;
      return n == Tok::K_IDENT || (n == Tok::K_LBRACK && peek(2).type == Tok::K_RBRACK);
    }
    return false;
  }

  std::string parse_type() {
    std::string ty = adv().text;
    while (check(Tok::K_LBRACK) && peek(1).type == Tok::K_RBRACK) {
      adv(); adv();
      ty += "[]";
    }
    return ty;
  }

public:
  Parser(const std::vector<Token>& t, const std::string& f) : toks(t), file(f) {}

  Program parse_program() {
    Program p;
    if (check(Tok::K_PACKAGE)) {
      p.pkg_line = peek().line;
      adv();
      p.pkg_col = peek().col;
      int end_c = p.pkg_col;
      p.package_path = parse_dotted(end_c);
      expect(Tok::K_SEMI, "';' after package name");
    }
    while (check(Tok::K_IMPORT)) {
      adv();
      int ec = 0;
      p.imports.push_back(parse_dotted(ec));
      expect(Tok::K_SEMI, "';' after import");
    }
    while (!check(Tok::K_END)) {
      if (check(Tok::K_ENUM)) p.enums.push_back(parse_enum());
      else if (check(Tok::K_FN)) p.functions.push_back(parse_fn());
      else if (check(Tok::K_CLASS)) p.classes.push_back(parse_class());
      else p.top_stmts.push_back(parse_stmt());
    }
    return p;
  }

  EnumDecl parse_enum() {
    expect(Tok::K_ENUM, "'enum'");
    EnumDecl e;
    e.name = expect_ident("enum name");
    expect(Tok::K_LBRACE, "'{'");
    while (!check(Tok::K_RBRACE) && !check(Tok::K_END)) {
      e.variants.push_back(expect_ident("enum variant"));
      if (check(Tok::K_COMMA)) adv(); else break;
    }
    expect(Tok::K_RBRACE, "'}'");
    return e;
  }

  FnDecl parse_fn() {
    expect(Tok::K_FN, "'fn'");
    FnDecl f;
    f.name = expect_ident("function name");
    expect(Tok::K_LPAREN, "'('");
    if (!check(Tok::K_RPAREN)) {
      do {
        parse_type();
        f.params.push_back(expect_ident("parameter name"));
        if (check(Tok::K_COMMA)) adv(); else break;
      } while (true);
    }
    expect(Tok::K_RPAREN, "')'");
    if (check(Tok::K_ARROW)) { adv(); parse_type(); }
    f.body = parse_block();
    return f;
  }

  ClassDecl parse_class() {
    expect(Tok::K_CLASS, "'class'");
    ClassDecl c;
    c.name = expect_ident("class name");
    expect(Tok::K_LBRACE, "'{'");
    while (!check(Tok::K_RBRACE) && !check(Tok::K_END)) {
      if (check(Tok::K_FN)) {
        FnDecl m = parse_fn();
        c.methods[m.name] = std::move(m);
      } else {
        parse_type();
        c.fields.push_back(expect_ident("field name"));
        expect(Tok::K_SEMI, "';'");
      }
    }
    expect(Tok::K_RBRACE, "'}'");
    return c;
  }

  std::vector<StmtPtr> parse_block() {
    expect(Tok::K_LBRACE, "'{'");
    std::vector<StmtPtr> stmts;
    while (!check(Tok::K_RBRACE) && !check(Tok::K_END)) stmts.push_back(parse_stmt());
    expect(Tok::K_RBRACE, "'}'", "You might have an unclosed '{' block.");
    return stmts;
  }

  StmtPtr parse_stmt() {
    int l = peek().line, c = peek().col;
    if (check(Tok::K_CONST)) {
      adv();
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::VAR_DECL; s->line = l; s->col = c; s->is_const = true;
      s->type_name = starts_type() ? parse_type() : "var";
      s->name = expect_ident("constant name");
      expect(Tok::K_ASSIGN, "'='");
      s->expr = parse_expr();
      expect(Tok::K_SEMI, "';'");
      return s;
    }
    if (starts_type()) {
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::VAR_DECL; s->line = l; s->col = c;
      s->type_name = parse_type();
      s->name = expect_ident("variable name");
      if (check(Tok::K_ASSIGN)) { adv(); s->expr = parse_expr(); }
      expect(Tok::K_SEMI, "';'");
      return s;
    }
    if (check(Tok::K_RETURN)) {
      adv();
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::RETURN; s->line = l; s->col = c;
      if (!check(Tok::K_SEMI)) s->expr = parse_expr();
      expect(Tok::K_SEMI, "';'");
      return s;
    }
    if (check(Tok::K_THROW)) {
      adv();
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::THROW; s->line = l; s->col = c;
      s->expr = parse_expr();
      expect(Tok::K_SEMI, "';'");
      return s;
    }
    if (check(Tok::K_TRY)) {
      adv();
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::TRY; s->line = l; s->col = c;
      s->body = parse_block();
      expect(Tok::K_CATCH, "'catch'");
      expect(Tok::K_LPAREN, "'('");
      s->name = expect_ident("catch variable");
      expect(Tok::K_RPAREN, "')'");
      s->else_body = parse_block();
      return s;
    }
    if (check(Tok::K_IF)) {
      adv(); expect(Tok::K_LPAREN, "'('");
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::IF; s->line = l; s->col = c;
      s->expr = parse_expr();
      expect(Tok::K_RPAREN, "')'");
      s->body = parse_block();
      if (check(Tok::K_ELSE)) {
        adv();
        if (check(Tok::K_IF)) s->else_body = {parse_stmt()};
        else s->else_body = parse_block();
      }
      return s;
    }
    if (check(Tok::K_MATCH)) {
      adv(); expect(Tok::K_LPAREN, "'('");
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::MATCH; s->line = l; s->col = c;
      s->expr = parse_expr();
      expect(Tok::K_RPAREN, "')'");
      expect(Tok::K_LBRACE, "'{'");
      while (!check(Tok::K_RBRACE) && !check(Tok::K_END)) {
        if (check(Tok::K_CASE)) {
          adv();
          ExprPtr pat = parse_expr();
          expect(Tok::K_COLON, "':'");
          s->cases.push_back({pat, parse_block()});
        } else if (check(Tok::K_DEFAULT)) {
          adv();
          expect(Tok::K_COLON, "':'");
          s->else_body = parse_block();
        } else {
          throw LxDiagnostic("SyntaxError", "expected 'case' or 'default' inside match", file, peek().line, peek().col);
        }
      }
      expect(Tok::K_RBRACE, "'}'");
      return s;
    }
    if (check(Tok::K_WHILE)) {
      adv(); expect(Tok::K_LPAREN, "'('");
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::WHILE; s->line = l; s->col = c;
      s->expr = parse_expr();
      expect(Tok::K_RPAREN, "')'");
      s->body = parse_block();
      return s;
    }
    if (check(Tok::K_FOR)) {
      adv(); expect(Tok::K_LPAREN, "'('");
      if (check(Tok::K_IDENT) && peek(1).type == Tok::K_IN) {
        std::string vname = expect_ident("loop variable");
        expect(Tok::K_IN, "'in'");
        ExprPtr first = parse_expr();
        if (check(Tok::K_DOTDOT)) {
          adv();
          auto s = std::make_shared<Stmt>();
          s->kind = Stmt::FOR_RANGE; s->line = l; s->col = c;
          s->name = vname; s->expr = first; s->expr2 = parse_expr();
          expect(Tok::K_RPAREN, "')'");
          s->body = parse_block();
          return s;
        }
        auto s = std::make_shared<Stmt>();
        s->kind = Stmt::FOR_IN; s->line = l; s->col = c;
        s->name = vname; s->expr = first;
        expect(Tok::K_RPAREN, "')'");
        s->body = parse_block();
        return s;
      }
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::FOR; s->line = l; s->col = c;
      if (check(Tok::K_SEMI)) adv(); else s->init_stmt = parse_stmt();
      if (!check(Tok::K_SEMI)) s->expr = parse_expr();
      expect(Tok::K_SEMI, "';'");
      if (!check(Tok::K_RPAREN)) s->step_stmt = parse_assign_or_expr();
      expect(Tok::K_RPAREN, "')'");
      s->body = parse_block();
      return s;
    }
    if (check(Tok::K_BREAK)) { adv(); expect(Tok::K_SEMI, "';'"); auto s = std::make_shared<Stmt>(); s->kind = Stmt::BREAK; return s; }
    if (check(Tok::K_CONTINUE)) { adv(); expect(Tok::K_SEMI, "';'"); auto s = std::make_shared<Stmt>(); s->kind = Stmt::CONTINUE; return s; }
    auto s = parse_assign_or_expr();
    expect(Tok::K_SEMI, "';'");
    return s;
  }

  StmtPtr parse_assign_or_expr() {
    int l = peek().line, c = peek().col;
    ExprPtr lhs = parse_expr();
    Tok k = peek().type;
    if (k == Tok::K_ASSIGN || k == Tok::K_PLUS_EQ || k == Tok::K_MINUS_EQ || k == Tok::K_STAR_EQ || k == Tok::K_SLASH_EQ || k == Tok::K_MOD_EQ) {
      adv();
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::ASSIGN; s->line = l; s->col = c; s->op = k;
      s->expr = lhs; s->expr2 = parse_expr();
      return s;
    }
    if (k == Tok::K_INC || k == Tok::K_DEC) {
      adv();
      auto one = std::make_shared<Expr>(); one->kind = Expr::LIT_INT; one->ival = 1;
      auto s = std::make_shared<Stmt>();
      s->kind = Stmt::ASSIGN; s->line = l; s->col = c;
      s->op = (k == Tok::K_INC) ? Tok::K_PLUS_EQ : Tok::K_MINUS_EQ;
      s->expr = lhs; s->expr2 = one;
      return s;
    }
    auto s = std::make_shared<Stmt>();
    s->kind = Stmt::EXPR_STMT; s->line = l; s->col = c; s->expr = lhs;
    return s;
  }

  ExprPtr parse_expr() { return parse_ternary(); }
  ExprPtr parse_ternary() {
    ExprPtr cond = parse_or();
    if (check(Tok::K_QUESTION)) {
      int l = peek().line, c = peek().col;
      adv();
      ExprPtr t = parse_expr();
      expect(Tok::K_COLON, "':'");
      ExprPtr e = parse_ternary();
      auto x = std::make_shared<Expr>();
      x->kind = Expr::TERNARY; x->line = l; x->col = c; x->a = cond; x->b = t; x->c = e;
      return x;
    }
    return cond;
  }
  ExprPtr parse_or() {
    ExprPtr e = parse_and();
    while (check(Tok::K_OR)) { Tok op = adv().type; auto x = std::make_shared<Expr>(); x->kind = Expr::BIN; x->op = op; x->a = e; x->b = parse_and(); e = x; }
    return e;
  }
  ExprPtr parse_and() {
    ExprPtr e = parse_eq();
    while (check(Tok::K_AND)) { Tok op = adv().type; auto x = std::make_shared<Expr>(); x->kind = Expr::BIN; x->op = op; x->a = e; x->b = parse_eq(); e = x; }
    return e;
  }
  ExprPtr parse_eq() {
    ExprPtr e = parse_cmp();
    while (check(Tok::K_EQ) || check(Tok::K_NEQ)) { Tok op = adv().type; auto x = std::make_shared<Expr>(); x->kind = Expr::BIN; x->op = op; x->a = e; x->b = parse_cmp(); e = x; }
    return e;
  }
  ExprPtr parse_cmp() {
    ExprPtr e = parse_term();
    while (check(Tok::K_LT) || check(Tok::K_LTE) || check(Tok::K_GT) || check(Tok::K_GTE)) { Tok op = adv().type; auto x = std::make_shared<Expr>(); x->kind = Expr::BIN; x->op = op; x->a = e; x->b = parse_term(); e = x; }
    return e;
  }
  ExprPtr parse_term() {
    ExprPtr e = parse_factor();
    while (check(Tok::K_PLUS) || check(Tok::K_MINUS)) { Tok op = adv().type; auto x = std::make_shared<Expr>(); x->kind = Expr::BIN; x->op = op; x->a = e; x->b = parse_factor(); e = x; }
    return e;
  }
  ExprPtr parse_factor() {
    ExprPtr e = parse_power();
    while (check(Tok::K_STAR) || check(Tok::K_SLASH) || check(Tok::K_PERCENT)) { Tok op = adv().type; auto x = std::make_shared<Expr>(); x->kind = Expr::BIN; x->op = op; x->a = e; x->b = parse_power(); e = x; }
    return e;
  }
  ExprPtr parse_power() {
    ExprPtr e = parse_unary();
    if (check(Tok::K_POW)) {
      Tok op = adv().type;
      auto x = std::make_shared<Expr>();
      x->kind = Expr::BIN; x->op = op; x->a = e; x->b = parse_power();
      return x;
    }
    return e;
  }
  ExprPtr parse_unary() {
    if (check(Tok::K_MINUS) || check(Tok::K_BANG)) {
      int l = peek().line, c = peek().col;
      Tok op = adv().type;
      auto x = std::make_shared<Expr>(); x->kind = Expr::UNARY; x->line = l; x->col = c; x->op = op; x->a = parse_unary();
      return x;
    }
    return parse_postfix();
  }
  ExprPtr parse_postfix() {
    ExprPtr e = parse_primary();
    while (true) {
      if (check(Tok::K_LPAREN)) {
        int l = peek().line, c = peek().col;
        adv();
        auto x = std::make_shared<Expr>(); x->kind = Expr::CALL; x->line = l; x->col = c; x->a = e;
        if (!check(Tok::K_RPAREN)) {
          do { x->list.push_back(parse_expr()); if (check(Tok::K_COMMA)) adv(); else break; } while (true);
        }
        expect(Tok::K_RPAREN, "')'");
        e = x;
      } else if (check(Tok::K_DOT)) {
        int l = peek().line, c = peek().col;
        adv();
        auto x = std::make_shared<Expr>(); x->kind = Expr::MEMBER; x->line = l; x->col = c; x->a = e;
        x->sval = expect_member_name();
        e = x;
      } else if (check(Tok::K_LBRACK)) {
        int l = peek().line, c = peek().col;
        adv();
        auto x = std::make_shared<Expr>(); x->kind = Expr::INDEX; x->line = l; x->col = c; x->a = e;
        x->b = parse_expr();
        expect(Tok::K_RBRACK, "']'");
        e = x;
      } else break;
    }
    return e;
  }
  ExprPtr parse_primary() {
    const Token& t = adv();
    auto x = std::make_shared<Expr>(); x->line = t.line; x->col = t.col;
    if (t.type == Tok::K_INT) { x->kind = Expr::LIT_INT; x->ival = t.ival; return x; }
    if (t.type == Tok::K_FLOAT) { x->kind = Expr::LIT_FLOAT; x->fval = t.fval; return x; }
    if (t.type == Tok::K_STR) { x->kind = Expr::LIT_STR; x->sval = t.text; return x; }
    if (t.type == Tok::K_TRUE) { x->kind = Expr::LIT_BOOL; x->bval = true; return x; }
    if (t.type == Tok::K_FALSE) { x->kind = Expr::LIT_BOOL; x->bval = false; return x; }
    if (t.type == Tok::K_NULL_KW) { x->kind = Expr::LIT_NULL; return x; }
    if (t.type == Tok::K_THIS) { x->kind = Expr::THIS; return x; }
    if (t.type == Tok::K_IDENT) { x->kind = Expr::IDENT; x->sval = t.text; return x; }
    if (t.type == Tok::K_NEW) {
      x->kind = Expr::NEW;
      x->sval = expect_ident("class name");
      expect(Tok::K_LPAREN, "'('");
      if (!check(Tok::K_RPAREN)) {
        do { x->list.push_back(parse_expr()); if (check(Tok::K_COMMA)) adv(); else break; } while (true);
      }
      expect(Tok::K_RPAREN, "')'");
      return x;
    }
    if (t.type == Tok::K_LBRACK) {
      x->kind = Expr::ARRAY;
      if (!check(Tok::K_RBRACK)) {
        do { x->list.push_back(parse_expr()); if (check(Tok::K_COMMA)) adv(); else break; } while (true);
      }
      expect(Tok::K_RBRACK, "']'");
      return x;
    }
    if (t.type == Tok::K_LBRACE) {
      x->kind = Expr::MAP;
      if (!check(Tok::K_RBRACE)) {
        do {
          ExprPtr k = parse_expr();
          expect(Tok::K_COLON, "':'");
          ExprPtr v = parse_expr();
          x->entries.emplace_back(k, v);
          if (check(Tok::K_COMMA)) adv(); else break;
        } while (true);
      }
      expect(Tok::K_RBRACE, "'}'");
      return x;
    }
    if (t.type == Tok::K_LPAREN) {
      ExprPtr inner = parse_expr();
      expect(Tok::K_RPAREN, "')'");
      return inner;
    }
    throw LxDiagnostic("SyntaxError", "unexpected token '" + t.text + "'", file, t.line, t.col, static_cast<int>(t.text.size()));
  }
};

// ---- Runtime Value & GC Tracker ----
struct Value;
struct LxArray { std::vector<Value> items; };
struct LxMap {
  std::map<std::string, Value> entries;
  bool is_module = false;
};
struct LxInstance { std::string cls_name; std::map<std::string, Value> fields; };
struct LxCallable { std::function<Value(const std::vector<Value>&)> fn; };

struct Value {
  using Var = std::variant<std::monostate, int64_t, double, bool, std::string,
                           std::shared_ptr<LxArray>, std::shared_ptr<LxMap>,
                           std::shared_ptr<LxInstance>, std::shared_ptr<LxCallable>>;
  Var v;
  Value() : v(std::monostate{}) {}
  Value(int64_t x) : v(x) {}
  Value(double x) : v(x) {}
  Value(bool x) : v(x) {}
  Value(std::string x) : v(std::move(x)) {}
  Value(std::shared_ptr<LxArray> x) : v(std::move(x)) {}
  Value(std::shared_ptr<LxMap> x) : v(std::move(x)) {}
  Value(std::shared_ptr<LxInstance> x) : v(std::move(x)) {}
  Value(std::shared_ptr<LxCallable> x) : v(std::move(x)) {}

  bool is_null() const { return std::holds_alternative<std::monostate>(v); }
  bool is_int() const { return std::holds_alternative<int64_t>(v); }
  bool is_float() const { return std::holds_alternative<double>(v); }
  bool is_num() const { return is_int() || is_float(); }
  bool is_bool() const { return std::holds_alternative<bool>(v); }
  bool is_str() const { return std::holds_alternative<std::string>(v); }
  double as_double() const { return is_int() ? static_cast<double>(std::get<int64_t>(v)) : (is_float() ? std::get<double>(v) : 0.0); }
  int64_t as_int() const { return is_int() ? std::get<int64_t>(v) : (is_float() ? static_cast<int64_t>(std::get<double>(v)) : (is_bool() ? (std::get<bool>(v) ? 1 : 0) : 0)); }
  bool truthy() const {
    if (is_null()) return false;
    if (is_bool()) return std::get<bool>(v);
    if (is_int()) return std::get<int64_t>(v) != 0;
    if (is_float()) return std::get<double>(v) != 0.0;
    if (is_str()) return !std::get<std::string>(v).empty();
    return true;
  }
  std::string to_str() const {
    if (is_null()) return "null";
    if (is_bool()) return std::get<bool>(v) ? "true" : "false";
    if (is_int()) return std::to_string(std::get<int64_t>(v));
    if (is_float()) {
      std::ostringstream oss; oss << std::get<double>(v); return oss.str();
    }
    if (is_str()) return std::get<std::string>(v);
    if (std::holds_alternative<std::shared_ptr<LxArray>>(v)) {
      const auto& items = std::get<std::shared_ptr<LxArray>>(v)->items;
      std::string out = "[";
      for (size_t i = 0; i < items.size(); ++i) {
        if (i) out += ", ";
        out += items[i].to_str();
      }
      return out + "]";
    }
    if (std::holds_alternative<std::shared_ptr<LxMap>>(v)) {
      const auto& entries = std::get<std::shared_ptr<LxMap>>(v)->entries;
      std::string out = "{";
      size_t idx = 0;
      for (const auto& [k, val] : entries) {
        if (idx++) out += ", ";
        out += k + ": " + val.to_str();
      }
      return out + "}";
    }
    if (std::holds_alternative<std::shared_ptr<LxInstance>>(v)) {
      return "<" + std::get<std::shared_ptr<LxInstance>>(v)->cls_name + ">";
    }
    return "<fn>";
  }
};

struct ReturnSig { Value val; };
struct BreakSig {};
struct ContinueSig {};
struct ThrowSig { std::string msg; };

struct Env : public std::enable_shared_from_this<Env> {
  std::map<std::string, Value> vars;
  std::shared_ptr<Env> parent;
  explicit Env(std::shared_ptr<Env> p = nullptr) : parent(std::move(p)) {}
  std::shared_ptr<Env> find(const std::string& name) {
    if (vars.count(name)) return shared_from_this();
    return parent ? parent->find(name) : nullptr;
  }
  std::vector<std::string> all_names() const {
    std::vector<std::string> res;
    for (const auto& [k, _] : vars) res.push_back(k);
    if (parent) {
      auto p = parent->all_names();
      res.insert(res.end(), p.begin(), p.end());
    }
    return res;
  }
};

static std::string file_stem(const std::string& path_str) {
  size_t slash = path_str.find_last_of("/\\");
  std::string base = (slash == std::string::npos) ? path_str : path_str.substr(slash + 1);
  size_t dot = base.rfind('.');
  return (dot == std::string::npos) ? base : base.substr(0, dot);
}

static std::string parent_dir(const std::string& path_str) {
  size_t slash = path_str.find_last_of("/\\");
  return (slash == std::string::npos) ? "." : path_str.substr(0, slash);
}

class VM {
  std::map<std::string, FnDecl> functions;
  std::map<std::string, ClassDecl> classes;
  std::set<std::string> visited;
  std::vector<std::weak_ptr<LxArray>> tracked_arrays;
  std::vector<std::weak_ptr<LxMap>> tracked_maps;
  std::vector<std::weak_ptr<LxInstance>> tracked_insts;
  size_t gc_runs = 0;
  std::string current_file;

  static std::mt19937_64& rng() {
    static std::mt19937_64 gen(static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
    return gen;
  }

  size_t live_count() {
    size_t c = 0;
    for (auto it = tracked_arrays.begin(); it != tracked_arrays.end();) {
      if (it->expired()) it = tracked_arrays.erase(it); else { ++c; ++it; }
    }
    for (auto it = tracked_maps.begin(); it != tracked_maps.end();) {
      if (it->expired()) it = tracked_maps.erase(it); else { ++c; ++it; }
    }
    for (auto it = tracked_insts.begin(); it != tracked_insts.end();) {
      if (it->expired()) it = tracked_insts.erase(it); else { ++c; ++it; }
    }
    return c;
  }

  void validate_package(const Program& prog, const std::string& fpath) {
    std::string stem = file_stem(fpath);
    if (prog.package_path.empty()) {
      throw LxDiagnostic(
          "PackageError",
          "missing package declaration in '" + stem + ".lx'",
          fpath, 1, 1, 1,
          "Every .lx class must start with 'package " + stem + ";' (or 'package ... ." + stem + ";').");
    }
    const std::string& last = prog.package_path.back();
    if (last != stem) {
      throw LxDiagnostic(
          "PackageError",
          "package name '" + last + "' does not match file name '" + stem + ".lx'",
          fpath, prog.pkg_line, prog.pkg_col, static_cast<int>(last.size()),
          "Change the package declaration to 'package " + stem + ";' to match '" + stem + ".lx'.");
    }
  }

  std::shared_ptr<LxCallable> fn_val(std::function<Value(const std::vector<Value>&)> f) {
    return std::make_shared<LxCallable>(LxCallable{std::move(f)});
  }

  static std::shared_ptr<LxMap> make_module() {
    auto m = std::make_shared<LxMap>();
    m->is_module = true;
    return m;
  }

  static bool values_equal(const Value& l, const Value& r) {
    if (l.is_int() && r.is_int()) return std::get<int64_t>(l.v) == std::get<int64_t>(r.v);
    if (l.is_num() && r.is_num()) return l.as_double() == r.as_double();
    if (l.v.index() != r.v.index()) return false;
    if (l.is_null()) return true;
    if (l.is_bool()) return std::get<bool>(l.v) == std::get<bool>(r.v);
    if (l.is_str()) return std::get<std::string>(l.v) == std::get<std::string>(r.v);
    return l.to_str() == r.to_str();
  }

  static void json_escape_str(const std::string& s, std::string& out) {
    out.push_back('"');
    for (unsigned char c : s) {
      switch (c) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
          if (c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof(b), "\\u%04x", c);
            out += b;
          } else {
            out.push_back(static_cast<char>(c));
          }
      }
    }
    out.push_back('"');
  }

  static void json_dump_val(const Value& val, std::string& out, int indent, int depth) {
    if (val.is_null()) { out += "null"; return; }
    if (val.is_bool()) { out += (std::get<bool>(val.v) ? "true" : "false"); return; }
    if (val.is_int()) { out += std::to_string(std::get<int64_t>(val.v)); return; }
    if (val.is_float()) {
      std::ostringstream oss; oss << std::get<double>(val.v); out += oss.str(); return;
    }
    if (val.is_str()) { json_escape_str(std::get<std::string>(val.v), out); return; }
    if (std::holds_alternative<std::shared_ptr<LxArray>>(val.v)) {
      const auto& items = std::get<std::shared_ptr<LxArray>>(val.v)->items;
      if (items.empty()) { out += "[]"; return; }
      out.push_back('[');
      for (size_t i = 0; i < items.size(); ++i) {
        if (i) out.push_back(',');
        if (indent > 0) { out.push_back('\n'); out.append(static_cast<size_t>((depth + 1) * indent), ' '); }
        json_dump_val(items[i], out, indent, depth + 1);
      }
      if (indent > 0) { out.push_back('\n'); out.append(static_cast<size_t>(depth * indent), ' '); }
      out.push_back(']');
      return;
    }
    if (std::holds_alternative<std::shared_ptr<LxMap>>(val.v)) {
      const auto& entries = std::get<std::shared_ptr<LxMap>>(val.v)->entries;
      if (entries.empty()) { out += "{}"; return; }
      out.push_back('{');
      size_t i = 0;
      for (const auto& [k, v] : entries) {
        if (i++) out.push_back(',');
        if (indent > 0) { out.push_back('\n'); out.append(static_cast<size_t>((depth + 1) * indent), ' '); }
        json_escape_str(k, out);
        out += (indent > 0 ? ": " : ":");
        json_dump_val(v, out, indent, depth + 1);
      }
      if (indent > 0) { out.push_back('\n'); out.append(static_cast<size_t>(depth * indent), ' '); }
      out.push_back('}');
      return;
    }
    json_escape_str(val.to_str(), out);
  }

  Value parse_json_str(const std::string& src, bool& ok_out) {
    size_t pos = 0;
    auto skip_ws = [&]() {
      while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\n' || src[pos] == '\r')) pos++;
    };
    auto parse_str_raw = [&](std::string& out) -> bool {
      if (pos >= src.size() || src[pos] != '"') return false;
      pos++;
      out.clear();
      while (pos < src.size()) {
        char c = src[pos++];
        if (c == '"') return true;
        if (c == '\\') {
          if (pos >= src.size()) return false;
          char e = src[pos++];
          switch (e) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
              if (pos + 4 > src.size()) return false;
              unsigned int cp = 0;
              for (int k = 0; k < 4; ++k) {
                char h = src[pos++];
                cp <<= 4;
                if (h >= '0' && h <= '9') cp |= static_cast<unsigned int>(h - '0');
                else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned int>(h - 'a' + 10);
                else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned int>(h - 'A' + 10);
                else return false;
              }
              if (cp < 0x80) out.push_back(static_cast<char>(cp));
              else if (cp < 0x800) {
                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
              } else {
                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
              }
              break;
            }
            default: return false;
          }
        } else {
          out.push_back(c);
        }
      }
      return false;
    };
    std::function<Value()> parse_val = [&]() -> Value {
      skip_ws();
      if (pos >= src.size()) { ok_out = false; return Value(); }
      char c = src[pos];
      if (c == 'n' && src.compare(pos, 4, "null") == 0) { pos += 4; return Value(); }
      if (c == 't' && src.compare(pos, 4, "true") == 0) { pos += 4; return true; }
      if (c == 'f' && src.compare(pos, 5, "false") == 0) { pos += 5; return false; }
      if (c == '"') {
        std::string s;
        if (!parse_str_raw(s)) { ok_out = false; return Value(); }
        return s;
      }
      if (c == '[') {
        pos++;
        auto arr = std::make_shared<LxArray>();
        skip_ws();
        if (pos < src.size() && src[pos] == ']') { pos++; tracked_arrays.push_back(arr); return arr; }
        while (pos < src.size()) {
          arr->items.push_back(parse_val());
          if (!ok_out) return Value();
          skip_ws();
          if (pos < src.size() && src[pos] == ',') { pos++; continue; }
          if (pos < src.size() && src[pos] == ']') { pos++; tracked_arrays.push_back(arr); return arr; }
          ok_out = false; return Value();
        }
        ok_out = false; return Value();
      }
      if (c == '{') {
        pos++;
        auto mp = std::make_shared<LxMap>();
        skip_ws();
        if (pos < src.size() && src[pos] == '}') { pos++; tracked_maps.push_back(mp); return mp; }
        while (pos < src.size()) {
          skip_ws();
          std::string key;
          if (!parse_str_raw(key)) { ok_out = false; return Value(); }
          skip_ws();
          if (pos >= src.size() || src[pos] != ':') { ok_out = false; return Value(); }
          pos++;
          Value val = parse_val();
          if (!ok_out) return Value();
          mp->entries[key] = std::move(val);
          skip_ws();
          if (pos < src.size() && src[pos] == ',') { pos++; continue; }
          if (pos < src.size() && src[pos] == '}') { pos++; tracked_maps.push_back(mp); return mp; }
          ok_out = false; return Value();
        }
        ok_out = false; return Value();
      }
      if (c == '-' || (c >= '0' && c <= '9')) {
        size_t start = pos;
        bool is_f = false;
        if (src[pos] == '-') pos++;
        if (pos >= src.size() || !std::isdigit(static_cast<unsigned char>(src[pos]))) { ok_out = false; return Value(); }
        while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) pos++;
        if (pos < src.size() && src[pos] == '.') {
          is_f = true; pos++;
          while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) pos++;
        }
        if (pos < src.size() && (src[pos] == 'e' || src[pos] == 'E')) {
          is_f = true; pos++;
          if (pos < src.size() && (src[pos] == '+' || src[pos] == '-')) pos++;
          while (pos < src.size() && std::isdigit(static_cast<unsigned char>(src[pos]))) pos++;
        }
        std::string ns = src.substr(start, pos - start);
        if (is_f) return std::strtod(ns.c_str(), nullptr);
        return static_cast<int64_t>(std::strtoll(ns.c_str(), nullptr, 10));
      }
      ok_out = false;
      return Value();
    };
    ok_out = true;
    Value v = parse_val();
    skip_ws();
    if (pos != src.size()) ok_out = false;
    return v;
  }

  void install_stdlib(const std::shared_ptr<Env>& root) {
    root->vars["print"] = fn_val([](const std::vector<Value>& a) {
      for (const auto& x : a) std::cout << x.to_str() << "\n";
      return Value();
    });
    root->vars["println"] = fn_val([](const std::vector<Value>& a) {
      if (a.empty()) std::cout << "\n";
      else for (const auto& x : a) std::cout << x.to_str() << "\n";
      return Value();
    });
    root->vars["len"] = fn_val([](const std::vector<Value>& a) -> Value {
      if (a.empty()) return int64_t(0);
      if (a[0].is_str()) return int64_t(std::get<std::string>(a[0].v).size());
      if (std::holds_alternative<std::shared_ptr<LxArray>>(a[0].v))
        return int64_t(std::get<std::shared_ptr<LxArray>>(a[0].v)->items.size());
      if (std::holds_alternative<std::shared_ptr<LxMap>>(a[0].v))
        return int64_t(std::get<std::shared_ptr<LxMap>>(a[0].v)->entries.size());
      return int64_t(0);
    });
    root->vars["to_str"] = fn_val([](const std::vector<Value>& a) -> Value {
      return a.empty() ? Value(std::string("")) : Value(a[0].to_str());
    });
    root->vars["to_int"] = fn_val([](const std::vector<Value>& a) -> Value {
      if (a.empty()) return int64_t(0);
      if (a[0].is_str()) return int64_t(std::strtoll(std::get<std::string>(a[0].v).c_str(), nullptr, 10));
      return a[0].as_int();
    });
    root->vars["to_float"] = fn_val([](const std::vector<Value>& a) -> Value {
      if (a.empty()) return 0.0;
      if (a[0].is_str()) return std::strtod(std::get<std::string>(a[0].v).c_str(), nullptr);
      return a[0].as_double();
    });
    root->vars["assert"] = fn_val([](const std::vector<Value>& a) -> Value {
      if (a.empty() || !a[0].truthy()) {
        std::string msg = a.size() > 1 ? a[1].to_str() : "assertion failed";
        throw ThrowSig{msg};
      }
      return Value();
    });

    auto math_mod = make_module();
    math_mod->entries["PI"] = 3.14159265358979323846;
    math_mod->entries["E"] = 2.71828182845904523536;
    math_mod->entries["add"] = fn_val([](const auto& a) -> Value { return (a[0].is_float() || a[1].is_float()) ? Value(a[0].as_double() + a[1].as_double()) : Value(a[0].as_int() + a[1].as_int()); });
    math_mod->entries["sub"] = fn_val([](const auto& a) -> Value { return (a[0].is_float() || a[1].is_float()) ? Value(a[0].as_double() - a[1].as_double()) : Value(a[0].as_int() - a[1].as_int()); });
    math_mod->entries["mul"] = fn_val([](const auto& a) -> Value { return (a[0].is_float() || a[1].is_float()) ? Value(a[0].as_double() * a[1].as_double()) : Value(a[0].as_int() * a[1].as_int()); });
    math_mod->entries["div"] = fn_val([](const auto& a) -> Value {
      if (a[1].as_double() == 0.0) throw ThrowSig{"Division by zero"};
      return (a[0].is_float() || a[1].is_float()) ? Value(a[0].as_double() / a[1].as_double()) : Value(a[0].as_int() / a[1].as_int());
    });
    math_mod->entries["mod"] = fn_val([](const auto& a) -> Value { return a[0].as_int() % a[1].as_int(); });
    math_mod->entries["pow"] = fn_val([](const auto& a) -> Value { return std::pow(a[0].as_double(), a[1].as_double()); });
    math_mod->entries["sqrt"] = fn_val([](const auto& a) -> Value { return std::sqrt(a[0].as_double()); });
    math_mod->entries["abs"] = fn_val([](const auto& a) -> Value { return a[0].is_float() ? Value(std::fabs(a[0].as_double())) : Value(static_cast<int64_t>(std::llabs(a[0].as_int()))); });
    math_mod->entries["min"] = fn_val([](const auto& a) -> Value { return std::min(a[0].as_int(), a[1].as_int()); });
    math_mod->entries["max"] = fn_val([](const auto& a) -> Value { return std::max(a[0].as_int(), a[1].as_int()); });
    math_mod->entries["clamp"] = fn_val([](const auto& a) -> Value { return std::clamp(a[0].as_int(), a[1].as_int(), a[2].as_int()); });
    math_mod->entries["sin"] = fn_val([](const auto& a) -> Value { return std::sin(a[0].as_double()); });
    math_mod->entries["cos"] = fn_val([](const auto& a) -> Value { return std::cos(a[0].as_double()); });
    math_mod->entries["tan"] = fn_val([](const auto& a) -> Value { return std::tan(a[0].as_double()); });
    math_mod->entries["log"] = fn_val([](const auto& a) -> Value { return std::log(a[0].as_double()); });
    math_mod->entries["exp"] = fn_val([](const auto& a) -> Value { return std::exp(a[0].as_double()); });
    math_mod->entries["floor"] = fn_val([](const auto& a) -> Value { return std::floor(a[0].as_double()); });
    math_mod->entries["ceil"] = fn_val([](const auto& a) -> Value { return std::ceil(a[0].as_double()); });
    math_mod->entries["round"] = fn_val([](const auto& a) -> Value { return std::round(a[0].as_double()); });
    math_mod->entries["hypot"] = fn_val([](const auto& a) -> Value { return std::hypot(a[0].as_double(), a[1].as_double()); });
    math_mod->entries["rand"] = fn_val([](const auto&) -> Value {
      std::uniform_real_distribution<double> d(0.0, 1.0); return d(rng());
    });
    math_mod->entries["rand_int"] = fn_val([](const auto& a) -> Value {
      std::uniform_int_distribution<int64_t> d(a[0].as_int(), a[1].as_int()); return d(rng());
    });
    root->vars["math"] = math_mod;

    auto io_mod = make_module();
    io_mod->entries["read_file"] = fn_val([](const auto& a) -> Value {
      std::ifstream ifs(a[0].to_str(), std::ios::binary);
      if (!ifs) return std::string("");
      std::ostringstream oss; oss << ifs.rdbuf(); return oss.str();
    });
    io_mod->entries["write_file"] = fn_val([](const auto& a) -> Value {
      std::ofstream ofs(a[0].to_str(), std::ios::binary);
      if (!ofs) return false;
      ofs << a[1].to_str();
      return ofs.good();
    });
    io_mod->entries["exists"] = fn_val([](const auto& a) -> Value {
      std::ifstream ifs(a[0].to_str()); return ifs.good();
    });
    io_mod->entries["input"] = fn_val([](const auto& a) -> Value {
      if (!a.empty()) std::cout << a[0].to_str() << std::flush;
      std::string line; std::getline(std::cin, line); return line;
    });
    root->vars["io"] = io_mod;
    root->vars["input"] = io_mod->entries["input"];

    auto gc_mod = make_module();
    gc_mod->entries["collect"] = fn_val([this](const auto&) -> Value { gc_runs++; live_count(); return Value(); });
    gc_mod->entries["stats"] = fn_val([this](const auto&) -> Value {
      std::cout << "[Lityx GC] live=" << live_count() << " collections=" << gc_runs << "\n";
      return Value();
    });
    gc_mod->entries["live_count"] = fn_val([this](const auto&) -> Value { return static_cast<int64_t>(live_count()); });
    gc_mod->entries["bytes"] = fn_val([this](const auto&) -> Value { return static_cast<int64_t>(live_count() * 64); });
    root->vars["gc"] = gc_mod;

    auto sys_mod = make_module();
    sys_mod->entries["clock"] = fn_val([](const auto&) -> Value {
      using namespace std::chrono;
      return static_cast<int64_t>(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
    });
    sys_mod->entries["sleep"] = fn_val([](const auto& a) -> Value {
      if (!a.empty()) std::this_thread::sleep_for(std::chrono::milliseconds(a[0].as_int()));
      return Value();
    });
    sys_mod->entries["exit"] = fn_val([](const auto& a) -> Value {
      std::exit(a.empty() ? 0 : static_cast<int>(a[0].as_int()));
      return Value();
    });
    root->vars["sys"] = sys_mod;

    // ---- random ----
    auto random_mod = make_module();
    random_mod->entries["seed"] = fn_val([](const auto& a) -> Value {
      if (!a.empty()) rng().seed(static_cast<uint64_t>(a[0].as_int()));
      return Value();
    });
    random_mod->entries["int"] = fn_val([](const auto& a) -> Value {
      int64_t lo = a.size() > 0 ? a[0].as_int() : 0;
      int64_t hi = a.size() > 1 ? a[1].as_int() : 100;
      if (hi < lo) std::swap(lo, hi);
      std::uniform_int_distribution<int64_t> d(lo, hi);
      return d(rng());
    });
    random_mod->entries["float"] = fn_val([](const auto&) -> Value {
      std::uniform_real_distribution<double> d(0.0, 1.0);
      return d(rng());
    });
    random_mod->entries["range"] = fn_val([](const auto& a) -> Value {
      double lo = a.size() > 0 ? a[0].as_double() : 0.0;
      double hi = a.size() > 1 ? a[1].as_double() : 1.0;
      if (hi < lo) std::swap(lo, hi);
      std::uniform_real_distribution<double> d(lo, hi);
      return d(rng());
    });
    random_mod->entries["bool"] = fn_val([](const auto&) -> Value {
      return (rng()() & 1ULL) != 0;
    });
    random_mod->entries["chance"] = fn_val([](const auto& a) -> Value {
      double p = a.empty() ? 0.5 : a[0].as_double();
      std::uniform_real_distribution<double> d(0.0, 1.0);
      return d(rng()) < p;
    });
    random_mod->entries["uuid"] = fn_val([](const auto&) -> Value {
      uint64_t a_u = (rng()() & 0xFFFFFFFFFFFF0FFFULL) | 0x0000000000004000ULL;
      uint64_t b_u = (rng()() & 0x3FFFFFFFFFFFFFFFULL) | 0x8000000000000000ULL;
      char buf[40];
      std::snprintf(buf, sizeof(buf), "%08x-%04x-%04x-%04x-%012llx",
                    static_cast<unsigned int>((a_u >> 32) & 0xFFFFFFFF),
                    static_cast<unsigned int>((a_u >> 16) & 0xFFFF),
                    static_cast<unsigned int>(a_u & 0xFFFF),
                    static_cast<unsigned int>((b_u >> 48) & 0xFFFF),
                    static_cast<unsigned long long>(b_u & 0xFFFFFFFFFFFFULL));
      return std::string(buf);
    });
    random_mod->entries["choice"] = fn_val([](const auto& a) -> Value {
      if (a.empty() || !std::holds_alternative<std::shared_ptr<LxArray>>(a[0].v)) return Value();
      auto arr = std::get<std::shared_ptr<LxArray>>(a[0].v);
      if (arr->items.empty()) return Value();
      std::uniform_int_distribution<size_t> d(0, arr->items.size() - 1);
      return arr->items[d(rng())];
    });
    random_mod->entries["shuffle"] = fn_val([](const auto& a) -> Value {
      if (a.empty() || !std::holds_alternative<std::shared_ptr<LxArray>>(a[0].v)) return Value();
      auto arr = std::get<std::shared_ptr<LxArray>>(a[0].v);
      for (size_t i = arr->items.size(); i > 1; --i) {
        std::uniform_int_distribution<size_t> d(0, i - 1);
        std::swap(arr->items[i - 1], arr->items[d(rng())]);
      }
      return arr;
    });
    root->vars["random"] = random_mod;

    // ---- time ----
    auto format_utc = [](int64_t unix_ms, bool iso) -> std::string {
      std::time_t secs = static_cast<std::time_t>(unix_ms / 1000);
      std::tm tm_buf{};
#ifdef _WIN32
      gmtime_s(&tm_buf, &secs);
#else
      gmtime_r(&secs, &tm_buf);
#endif
      char buf[48];
      std::snprintf(buf, sizeof(buf),
                    iso ? "%04d-%02d-%02dT%02d:%02d:%02dZ"
                        : "%04d-%02d-%02d %02d:%02d:%02d",
                    tm_buf.tm_year + 1900, tm_buf.tm_mon + 1, tm_buf.tm_mday,
                    tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec);
      return std::string(buf);
    };
    auto time_mod = make_module();
    time_mod->entries["now"] = fn_val([](const auto&) -> Value {
      using namespace std::chrono;
      return static_cast<int64_t>(duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count());
    });
    time_mod->entries["unix"] = fn_val([](const auto&) -> Value {
      using namespace std::chrono;
      return static_cast<int64_t>(duration_cast<seconds>(system_clock::now().time_since_epoch()).count());
    });
    time_mod->entries["mono_ns"] = fn_val([](const auto&) -> Value {
      using namespace std::chrono;
      return static_cast<int64_t>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
    });
    time_mod->entries["mono_ms"] = fn_val([](const auto&) -> Value {
      using namespace std::chrono;
      return static_cast<int64_t>(duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count());
    });
    time_mod->entries["sleep"] = fn_val([](const auto& a) -> Value {
      if (!a.empty() && a[0].as_int() > 0)
        std::this_thread::sleep_for(std::chrono::milliseconds(a[0].as_int()));
      return Value();
    });
    time_mod->entries["iso"] = fn_val([format_utc](const auto&) -> Value {
      using namespace std::chrono;
      int64_t ms = duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
      return format_utc(ms, true);
    });
    time_mod->entries["format"] = fn_val([format_utc](const auto& a) -> Value {
      int64_t ms = a.empty() ? 0 : a[0].as_int();
      return format_utc(ms, false);
    });
    root->vars["time"] = time_mod;

    // ---- os ----
    auto run_exec = [](const std::string& cmd) -> std::string {
#ifdef _WIN32
      FILE* pipe = _popen(cmd.c_str(), "r");
#else
      FILE* pipe = popen(cmd.c_str(), "r");
#endif
      if (!pipe) return "";
      std::string out;
      char buf[512];
      while (std::fgets(buf, sizeof(buf), pipe) != nullptr) out += buf;
#ifdef _WIN32
      _pclose(pipe);
#else
      pclose(pipe);
#endif
      while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
      return out;
    };

    auto os_mod = make_module();
    os_mod->entries["name"] = fn_val([](const auto&) -> Value {
#ifdef _WIN32
      return std::string("windows");
#elif defined(__APPLE__)
      return std::string("macos");
#else
      return std::string("linux");
#endif
    });
    os_mod->entries["arch"] = fn_val([](const auto&) -> Value {
#if defined(__x86_64__) || defined(_M_X64)
      return std::string("x86_64");
#elif defined(__aarch64__) || defined(_M_ARM64)
      return std::string("arm64");
#elif defined(__i386__) || defined(_M_IX86)
      return std::string("x86");
#else
      return std::string("unknown");
#endif
    });
    os_mod->entries["cpu_count"] = fn_val([](const auto&) -> Value {
      unsigned int n = std::thread::hardware_concurrency();
      return static_cast<int64_t>(n > 0 ? n : 1);
    });
    os_mod->entries["memory_mb"] = fn_val([](const auto&) -> Value {
#ifdef _WIN32
      MEMORYSTATUSEX st{};
      st.dwLength = sizeof(st);
      if (GlobalMemoryStatusEx(&st)) return static_cast<int64_t>(st.ullTotalPhys / (1024ULL * 1024ULL));
      return int64_t(0);
#else
      std::ifstream ifs("/proc/meminfo");
      std::string k, u;
      uint64_t kb = 0;
      while (ifs >> k >> kb >> u) {
        if (k == "MemTotal:") return static_cast<int64_t>(kb / 1024ULL);
      }
      return int64_t(0);
#endif
    });
    os_mod->entries["hostname"] = fn_val([](const auto&) -> Value {
      char buf[256]{};
#ifdef _WIN32
      DWORD sz = sizeof(buf);
      if (GetComputerNameA(buf, &sz)) return std::string(buf);
#else
      if (gethostname(buf, sizeof(buf)) == 0) return std::string(buf);
#endif
      return std::string("localhost");
    });
    os_mod->entries["user"] = fn_val([](const auto&) -> Value {
      const char* u = std::getenv("USER");
      if (!u) u = std::getenv("USERNAME");
      return std::string(u ? u : "user");
    });
    os_mod->entries["cwd"] = fn_val([](const auto&) -> Value {
      std::error_code ec;
      auto p = fs::current_path(ec);
      return ec ? std::string(".") : p.string();
    });
    os_mod->entries["env"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return std::string("");
      const char* v = std::getenv(a[0].to_str().c_str());
      return std::string(v ? v : "");
    });
    os_mod->entries["set_env"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 2) return false;
#ifdef _WIN32
      return _putenv_s(a[0].to_str().c_str(), a[1].to_str().c_str()) == 0;
#else
      return setenv(a[0].to_str().c_str(), a[1].to_str().c_str(), 1) == 0;
#endif
    });
    os_mod->entries["pid"] = fn_val([](const auto&) -> Value {
#ifdef _WIN32
      return static_cast<int64_t>(_getpid());
#else
      return static_cast<int64_t>(getpid());
#endif
    });
    os_mod->entries["read_file"] = io_mod->entries["read_file"];
    os_mod->entries["write_file"] = io_mod->entries["write_file"];
    os_mod->entries["exists"] = io_mod->entries["exists"];
    os_mod->entries["append_file"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 2) return false;
      std::ofstream ofs(a[0].to_str(), std::ios::binary | std::ios::app);
      if (!ofs) return false;
      ofs << a[1].to_str();
      return ofs.good();
    });
    os_mod->entries["is_dir"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return false;
      std::error_code ec;
      return fs::is_directory(a[0].to_str(), ec);
    });
    os_mod->entries["is_file"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return false;
      std::error_code ec;
      return fs::is_regular_file(a[0].to_str(), ec);
    });
    os_mod->entries["file_size"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return int64_t(-1);
      std::error_code ec;
      auto sz = fs::file_size(a[0].to_str(), ec);
      return ec ? int64_t(-1) : static_cast<int64_t>(sz);
    });
    os_mod->entries["mkdir"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return false;
      std::error_code ec;
      fs::create_directories(a[0].to_str(), ec);
      return !ec;
    });
    os_mod->entries["remove"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return false;
      std::error_code ec;
      return fs::remove_all(a[0].to_str(), ec) > 0;
    });
    os_mod->entries["list_dir"] = fn_val([this](const auto& a) -> Value {
      auto arr = std::make_shared<LxArray>();
      if (!a.empty()) {
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(a[0].to_str(), ec)) {
          arr->items.push_back(entry.path().filename().string());
        }
      }
      tracked_arrays.push_back(arr);
      return arr;
    });
    os_mod->entries["exec"] = fn_val([run_exec](const auto& a) -> Value {
      if (a.empty()) return std::string("");
      return run_exec(a[0].to_str());
    });
    os_mod->entries["exec_code"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return int64_t(-1);
      return static_cast<int64_t>(std::system(a[0].to_str().c_str()));
    });
    root->vars["os"] = os_mod;

    // ---- json ----
    auto json_mod = make_module();
    json_mod->entries["parse"] = fn_val([this](const auto& a) -> Value {
      if (a.empty()) return Value();
      bool ok = true;
      Value v = parse_json_str(a[0].to_str(), ok);
      if (!ok) throw ThrowSig{"JSONError: invalid JSON input"};
      return v;
    });
    json_mod->entries["stringify"] = fn_val([](const auto& a) -> Value {
      std::string out;
      if (!a.empty()) json_dump_val(a[0], out, 0, 0);
      else out = "null";
      return out;
    });
    json_mod->entries["pretty"] = fn_val([](const auto& a) -> Value {
      std::string out;
      if (!a.empty()) json_dump_val(a[0], out, 2, 0);
      else out = "null";
      return out;
    });
    json_mod->entries["valid"] = fn_val([this](const auto& a) -> Value {
      if (a.empty()) return false;
      bool ok = true;
      (void)parse_json_str(a[0].to_str(), ok);
      return ok;
    });
    root->vars["json"] = json_mod;

    // ---- http ----
    auto ensure_wsa = []() {
#ifdef _WIN32
      static bool inited = false;
      if (!inited) { WSADATA w{}; WSAStartup(MAKEWORD(2, 2), &w); inited = true; }
#endif
    };
    auto parse_http_raw = [this](const std::string& raw) -> Value {
      auto mp = std::make_shared<LxMap>();
      tracked_maps.push_back(mp);
      size_t hdr_end = raw.find("\r\n\r\n");
      size_t sep = 4;
      if (hdr_end == std::string::npos) { hdr_end = raw.find("\n\n"); sep = 2; }
      std::string head = (hdr_end == std::string::npos) ? raw : raw.substr(0, hdr_end);
      std::string body = (hdr_end == std::string::npos) ? "" : raw.substr(hdr_end + sep);
      int64_t status = 0;
      std::istringstream iss(head);
      std::string line;
      if (std::getline(iss, line)) {
        size_t sp = line.find(' ');
        if (sp != std::string::npos) status = std::atoi(line.c_str() + sp + 1);
      }
      auto hdrs = std::make_shared<LxMap>();
      tracked_maps.push_back(hdrs);
      bool is_chunked = false;
      while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t col = line.find(':');
        if (col != std::string::npos) {
          std::string k = line.substr(0, col);
          std::string v = line.substr(col + 1);
          while (!v.empty() && v.front() == ' ') v.erase(v.begin());
          for (char& ch : k) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
          if (k == "transfer-encoding") {
            std::string vl = v;
            for (char& ch : vl) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (vl.find("chunked") != std::string::npos) is_chunked = true;
          }
          hdrs->entries[k] = v;
        }
      }
      if (is_chunked) {
        std::string decoded;
        size_t p = 0;
        while (p < body.size()) {
          size_t eol = body.find("\r\n", p);
          size_t eol_len = 2;
          if (eol == std::string::npos) { eol = body.find('\n', p); eol_len = 1; }
          if (eol == std::string::npos) break;
          std::string sz_str = body.substr(p, eol - p);
          size_t semi = sz_str.find(';');
          if (semi != std::string::npos) sz_str = sz_str.substr(0, semi);
          unsigned long chunk_sz = std::strtoul(sz_str.c_str(), nullptr, 16);
          p = eol + eol_len;
          if (chunk_sz == 0) break;
          size_t avail = std::min<size_t>(chunk_sz, body.size() - p);
          decoded.append(body, p, avail);
          p += avail;
          if (p + 1 < body.size() && body[p] == '\r' && body[p + 1] == '\n') p += 2;
          else if (p < body.size() && body[p] == '\n') p += 1;
        }
        body = std::move(decoded);
      }
      mp->entries["status"] = status;
      mp->entries["ok"] = (status >= 200 && status < 400);
      mp->entries["body"] = body;
      mp->entries["headers"] = hdrs;
      return mp;
    };
    auto do_http_req = [this, ensure_wsa, run_exec, parse_http_raw](
                           const std::string& method, const std::string& u_str,
                           const std::string& b_str, const std::shared_ptr<LxMap>& hdrs) -> Value {
      ensure_wsa();
      auto make_err = [&](const std::string& msg) -> Value {
        auto mp = std::make_shared<LxMap>();
        tracked_maps.push_back(mp);
        mp->entries["status"] = int64_t(0);
        mp->entries["ok"] = false;
        mp->entries["body"] = msg;
        mp->entries["headers"] = std::make_shared<LxMap>();
        return mp;
      };
      std::string scheme = "http", host, port = "80", path = "/";
      size_t sp = u_str.find("://");
      size_t rs = 0;
      if (sp != std::string::npos) { scheme = u_str.substr(0, sp); rs = sp + 3; }
      size_t sl = u_str.find('/', rs);
      std::string hp = (sl == std::string::npos) ? u_str.substr(rs) : u_str.substr(rs, sl - rs);
      path = (sl == std::string::npos) ? "/" : u_str.substr(sl);
      size_t cp = hp.rfind(':');
      if (cp != std::string::npos) { host = hp.substr(0, cp); port = hp.substr(cp + 1); }
      else { host = hp; port = (scheme == "https") ? "443" : "80"; }
      if (host.empty()) return make_err("Invalid URL");
      if (scheme == "https") {
        std::string cmd = "curl -sS -i -X " + method + " \"" + u_str + "\"";
        if (!b_str.empty()) cmd += " -d '" + b_str + "'";
        return parse_http_raw(run_exec(cmd));
      }
      struct addrinfo hints{}, *res = nullptr;
      hints.ai_family = AF_UNSPEC;
      hints.ai_socktype = SOCK_STREAM;
      if (getaddrinfo(host.c_str(), port.c_str(), &hints, &res) != 0 || !res) {
        return make_err("DNS resolution failed");
      }
#ifdef _WIN32
      SOCKET sock = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
      bool invalid = (sock == INVALID_SOCKET);
#else
      int sock = socket(res->ai_family, res->ai_socktype, res->ai_protocol);
      bool invalid = (sock < 0);
#endif
      if (invalid) { freeaddrinfo(res); return make_err("Socket error"); }
      if (connect(sock, res->ai_addr, static_cast<int>(res->ai_addrlen)) != 0) {
#ifdef _WIN32
        closesocket(sock);
#else
        close(sock);
#endif
        freeaddrinfo(res);
        return make_err("Connection refused");
      }
      freeaddrinfo(res);
      std::ostringstream req;
      req << method << " " << path << " HTTP/1.1\r\n"
          << "Host: " << host << ":" << port << "\r\n"
          << "User-Agent: Lityx/1.0\r\n"
          << "Connection: close\r\n";
      bool has_ct = false;
      if (hdrs) {
        for (const auto& [hk, hv] : hdrs->entries) {
          if (hk == "Content-Type" || hk == "content-type") has_ct = true;
          req << hk << ": " << hv.to_str() << "\r\n";
        }
      }
      if (!b_str.empty()) {
        if (!has_ct) req << "Content-Type: application/json\r\n";
        req << "Content-Length: " << b_str.size() << "\r\n";
      }
      req << "\r\n" << b_str;
      std::string payload = req.str();
      send(sock, payload.data(), static_cast<int>(payload.size()), 0);
      std::string raw;
      char buf[4096];
      for (;;) {
        int n = recv(sock, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
      }
#ifdef _WIN32
      closesocket(sock);
#else
      close(sock);
#endif
      return parse_http_raw(raw);
    };

    auto http_mod = make_module();
    http_mod->entries["request"] = fn_val([do_http_req](const auto& a) -> Value {
      std::string m = a.size() > 0 ? a[0].to_str() : "GET";
      std::string u = a.size() > 1 ? a[1].to_str() : "";
      std::string b = a.size() > 2 ? a[2].to_str() : "";
      std::shared_ptr<LxMap> h = (a.size() > 3 && std::holds_alternative<std::shared_ptr<LxMap>>(a[3].v))
                                     ? std::get<std::shared_ptr<LxMap>>(a[3].v)
                                     : nullptr;
      return do_http_req(m, u, b, h);
    });
    http_mod->entries["get"] = fn_val([do_http_req](const auto& a) -> Value {
      return do_http_req("GET", a.empty() ? "" : a[0].to_str(), "", nullptr);
    });
    http_mod->entries["post"] = fn_val([do_http_req](const auto& a) -> Value {
      auto h = std::make_shared<LxMap>();
      if (a.size() > 2 && !a[2].to_str().empty()) h->entries["Content-Type"] = a[2].to_str();
      return do_http_req("POST", a.size() > 0 ? a[0].to_str() : "", a.size() > 1 ? a[1].to_str() : "", h);
    });
    http_mod->entries["download"] = fn_val([do_http_req](const auto& a) -> Value {
      if (a.size() < 2) return false;
      Value res = do_http_req("GET", a[0].to_str(), "", nullptr);
      if (!std::holds_alternative<std::shared_ptr<LxMap>>(res.v)) return false;
      auto mp = std::get<std::shared_ptr<LxMap>>(res.v);
      if (!mp->entries["ok"].truthy()) return false;
      std::ofstream ofs(a[1].to_str(), std::ios::binary);
      if (!ofs) return false;
      ofs << mp->entries["body"].to_str();
      return ofs.good();
    });
    http_mod->entries["serve_once"] = fn_val([ensure_wsa](const auto& a) -> Value {
      if (a.size() < 3) return false;
      ensure_wsa();
      int64_t port = a[0].as_int();
      int64_t status = a[1].as_int();
      std::string body = a[2].to_str();
      std::string ct = (a.size() > 3 && !a[3].to_str().empty()) ? a[3].to_str() : "text/plain";
#ifdef _WIN32
      SOCKET srv = socket(AF_INET, SOCK_STREAM, 0);
      if (srv == INVALID_SOCKET) return false;
#else
      int srv = socket(AF_INET, SOCK_STREAM, 0);
      if (srv < 0) return false;
#endif
      int opt = 1;
      setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
      sockaddr_in addr{};
      addr.sin_family = AF_INET;
      addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      addr.sin_port = htons(static_cast<uint16_t>(port));
      if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(srv, 4) != 0) {
#ifdef _WIN32
        closesocket(srv);
#else
        close(srv);
#endif
        return false;
      }
#ifdef _WIN32
      SOCKET cli = accept(srv, nullptr, nullptr);
      if (cli != INVALID_SOCKET) {
#else
      int cli = accept(srv, nullptr, nullptr);
      if (cli >= 0) {
#endif
        char rbuf[2048];
        (void)recv(cli, rbuf, sizeof(rbuf), 0);
        std::ostringstream resp;
        resp << "HTTP/1.1 " << status << " OK\r\n"
             << "Content-Type: " << ct << "\r\n"
             << "Content-Length: " << body.size() << "\r\n"
             << "Connection: close\r\n\r\n"
             << body;
        std::string rs = resp.str();
        send(cli, rs.data(), static_cast<int>(rs.size()), 0);
#ifdef _WIN32
        closesocket(cli);
#else
        close(cli);
#endif
      }
#ifdef _WIN32
      closesocket(srv);
#else
      close(srv);
#endif
      return true;
    });
    http_mod->entries["url_encode"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return std::string("");
      std::string in = a[0].to_str();
      std::ostringstream out;
      out << std::hex << std::uppercase;
      for (unsigned char c : in) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') out << static_cast<char>(c);
        else out << '%' << std::setw(2) << std::setfill('0') << static_cast<int>(c);
      }
      return out.str();
    });
    http_mod->entries["url_decode"] = fn_val([](const auto& a) -> Value {
      if (a.empty()) return std::string("");
      std::string in = a[0].to_str(), out;
      for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
          unsigned int v = 0;
          std::sscanf(in.substr(i + 1, 2).c_str(), "%x", &v);
          out.push_back(static_cast<char>(v));
          i += 2;
        } else if (in[i] == '+') {
          out.push_back(' ');
        } else {
          out.push_back(in[i]);
        }
      }
      return out;
    });
    root->vars["http"] = http_mod;

    // ---- ligame (2D Game Engine) ----
    auto g = std::make_shared<FastGameFB>();
    auto put_px = [g](int64_t x, int64_t y, int64_t r, int64_t gr, int64_t b) {
      if (!g->initialized || x < 0 || y < 0 || x >= g->width || y >= g->height) return;
      size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(g->width) + static_cast<size_t>(x)) * 3;
      g->rgb[idx] = static_cast<uint8_t>(std::clamp<int64_t>(r, 0, 255));
      g->rgb[idx + 1] = static_cast<uint8_t>(std::clamp<int64_t>(gr, 0, 255));
      g->rgb[idx + 2] = static_cast<uint8_t>(std::clamp<int64_t>(b, 0, 255));
    };
    auto glyph = [](char ch) -> const uint8_t* {
      static const uint8_t empty[5] = {0, 0, 0, 0, 0};
      static const uint8_t digits[10][5] = {
          {0x3E, 0x51, 0x49, 0x45, 0x3E}, {0x00, 0x42, 0x7F, 0x40, 0x00},
          {0x42, 0x61, 0x51, 0x49, 0x46}, {0x21, 0x41, 0x45, 0x4B, 0x31},
          {0x18, 0x14, 0x12, 0x7F, 0x10}, {0x27, 0x45, 0x45, 0x45, 0x39},
          {0x3C, 0x4A, 0x49, 0x49, 0x30}, {0x01, 0x71, 0x09, 0x05, 0x03},
          {0x36, 0x49, 0x49, 0x49, 0x36}, {0x06, 0x49, 0x49, 0x29, 0x1E}};
      static const uint8_t upper[26][5] = {
          {0x7E, 0x11, 0x11, 0x11, 0x7E}, {0x7F, 0x49, 0x49, 0x49, 0x36},
          {0x3E, 0x41, 0x41, 0x41, 0x22}, {0x7F, 0x41, 0x41, 0x22, 0x1C},
          {0x7F, 0x49, 0x49, 0x49, 0x41}, {0x7F, 0x09, 0x09, 0x09, 0x01},
          {0x3E, 0x41, 0x49, 0x49, 0x7A}, {0x7F, 0x08, 0x08, 0x08, 0x7F},
          {0x00, 0x41, 0x7F, 0x41, 0x00}, {0x20, 0x40, 0x41, 0x3F, 0x01},
          {0x7F, 0x08, 0x14, 0x22, 0x41}, {0x7F, 0x40, 0x40, 0x40, 0x40},
          {0x7F, 0x02, 0x0C, 0x02, 0x7F}, {0x7F, 0x04, 0x08, 0x10, 0x7F},
          {0x3E, 0x41, 0x41, 0x41, 0x3E}, {0x7F, 0x09, 0x09, 0x09, 0x06},
          {0x3E, 0x41, 0x51, 0x21, 0x5E}, {0x7F, 0x09, 0x19, 0x29, 0x46},
          {0x46, 0x49, 0x49, 0x49, 0x31}, {0x01, 0x01, 0x7F, 0x01, 0x01},
          {0x3F, 0x40, 0x40, 0x40, 0x3F}, {0x1F, 0x20, 0x40, 0x20, 0x1F},
          {0x3F, 0x40, 0x38, 0x40, 0x3F}, {0x63, 0x14, 0x08, 0x14, 0x63},
          {0x07, 0x08, 0x70, 0x08, 0x07}, {0x61, 0x51, 0x49, 0x45, 0x43}};
      if (ch >= '0' && ch <= '9') return digits[ch - '0'];
      char u = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
      if (u >= 'A' && u <= 'Z') return upper[u - 'A'];
      if (ch == ':') { static const uint8_t c[5] = {0x00, 0x36, 0x36, 0x00, 0x00}; return c; }
      if (ch == '-') { static const uint8_t c[5] = {0x08, 0x08, 0x08, 0x08, 0x08}; return c; }
      if (ch == '+') { static const uint8_t c[5] = {0x08, 0x08, 0x3E, 0x08, 0x08}; return c; }
      if (ch == '!') { static const uint8_t c[5] = {0x00, 0x00, 0x5F, 0x00, 0x00}; return c; }
      if (ch == '.') { static const uint8_t c[5] = {0x00, 0x60, 0x60, 0x00, 0x00}; return c; }
      if (ch == ',') { static const uint8_t c[5] = {0x00, 0x50, 0x30, 0x00, 0x00}; return c; }
      if (ch == '/') { static const uint8_t c[5] = {0x20, 0x10, 0x08, 0x04, 0x02}; return c; }
      if (ch == '|') { static const uint8_t c[5] = {0x00, 0x00, 0x7F, 0x00, 0x00}; return c; }
      if (ch == '[') { static const uint8_t c[5] = {0x00, 0x7F, 0x41, 0x41, 0x00}; return c; }
      if (ch == ']') { static const uint8_t c[5] = {0x00, 0x41, 0x41, 0x7F, 0x00}; return c; }
      if (ch == '(') { static const uint8_t c[5] = {0x00, 0x1C, 0x22, 0x41, 0x00}; return c; }
      if (ch == ')') { static const uint8_t c[5] = {0x00, 0x41, 0x22, 0x1C, 0x00}; return c; }
      if (ch == '%') { static const uint8_t c[5] = {0x23, 0x13, 0x08, 0x64, 0x62}; return c; }
      if (ch == '?') { static const uint8_t c[5] = {0x02, 0x01, 0x51, 0x09, 0x06}; return c; }
      if (ch == '_') { static const uint8_t c[5] = {0x40, 0x40, 0x40, 0x40, 0x40}; return c; }
      if (ch == '*') { static const uint8_t c[5] = {0x14, 0x08, 0x3E, 0x08, 0x14}; return c; }
      return empty;
    };

    auto ligame_mod = make_module();
    ligame_mod->entries["set_headless"] = fn_val([g](const auto& a) -> Value {
      g->headless = !a.empty() && a[0].truthy();
      return Value();
    });
    ligame_mod->entries["set_title"] = fn_val([g](const auto& a) -> Value {
      if (!a.empty()) g->title = a[0].to_str();
#ifdef _WIN32
      if (g->hwnd && !g->headless) SetWindowTextA(g->hwnd, g->title.c_str());
#endif
      return Value();
    });
    ligame_mod->entries["set_cursor"] = fn_val([g](const auto& a) -> Value {
      g->cursor_visible = a.empty() ? true : a[0].truthy();
#ifdef _WIN32
      if (g->hwnd && !g->headless) {
        POINT pt{};
        GetCursorPos(&pt);
        ScreenToClient(g->hwnd, &pt);
        RECT cr{};
        if (GetClientRect(g->hwnd, &cr) && PtInRect(&cr, pt)) {
          SetCursor(g->cursor_visible ? LoadCursorA(nullptr, IDC_ARROW) : nullptr);
        }
      }
#endif
      return Value();
    });
    ligame_mod->entries["limit_fps"] = fn_val([g](const auto& a) -> Value {
      int64_t f = a.empty() ? 0 : a[0].as_int();
      g->target_fps = f > 0 ? static_cast<int>(std::min<int64_t>(f, 240)) : 0;
      return Value();
    });
    ligame_mod->entries["init"] = fn_val([g](const auto& a) -> Value {
      g->title = a.size() > 0 ? a[0].to_str() : "Lityx 2D";
      g->width = (a.size() > 1 && a[1].as_int() > 0) ? static_cast<int>(a[1].as_int()) : 640;
      g->height = (a.size() > 2 && a[2].as_int() > 0) ? static_cast<int>(a[2].as_int()) : 480;
      g->rgb.assign(static_cast<size_t>(g->width) * static_cast<size_t>(g->height) * 3, 0);
      g->initialized = true;
      g->open = true;
      g->frame_count = 0;
      g->last_tp = std::chrono::steady_clock::now();
#ifdef _WIN32
      g->bgra.assign(static_cast<size_t>(g->width) * static_cast<size_t>(g->height) * 4, 0);
      if (!g->headless && g->hwnd == nullptr) {
        HINSTANCE hi = GetModuleHandleA(nullptr);
        static bool cls_reg = false;
        if (!cls_reg) {
          WNDCLASSA wc{};
          wc.style = CS_HREDRAW | CS_VREDRAW | CS_OWNDC;
          wc.lpfnWndProc = lx_fast_win_proc;
          wc.hInstance = hi;
          wc.hCursor = LoadCursorA(nullptr, IDC_ARROW);
          wc.hIcon = LoadIconA(nullptr, IDI_APPLICATION);
          wc.hbrBackground = reinterpret_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
          wc.lpszClassName = "LityxFastGameWin";
          RegisterClassA(&wc);
          cls_reg = true;
        }
        RECT rc{0, 0, g->width, g->height};
        AdjustWindowRect(&rc, WS_OVERLAPPEDWINDOW, FALSE);
        int win_w = rc.right - rc.left;
        int win_h = rc.bottom - rc.top;
        int scr_w = GetSystemMetrics(SM_CXSCREEN);
        int scr_h = GetSystemMetrics(SM_CYSCREEN);
        int pos_x = scr_w > win_w ? (scr_w - win_w) / 2 : CW_USEDEFAULT;
        int pos_y = scr_h > win_h ? (scr_h - win_h) / 2 : CW_USEDEFAULT;
        g->hwnd = CreateWindowExA(0, "LityxFastGameWin", g->title.c_str(),
                                  WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                                  pos_x, pos_y, win_w, win_h,
                                  nullptr, nullptr, hi, g.get());
        if (g->hwnd) {
          ShowWindow(g->hwnd, SW_SHOWNORMAL);
          UpdateWindow(g->hwnd);
          SetForegroundWindow(g->hwnd);
          MSG msg{};
          while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageA(&msg);
          }
        }
      }
#endif
      return true;
    });
    ligame_mod->entries["is_open"] = fn_val([g](const auto&) -> Value { return g->open; });
    ligame_mod->entries["pixel"] = fn_val([put_px](const auto& a) -> Value {
      if (a.size() >= 5) put_px(a[0].as_int(), a[1].as_int(), a[2].as_int(), a[3].as_int(), a[4].as_int());
      return Value();
    });
    ligame_mod->entries["clear"] = fn_val([g](const auto& a) -> Value {
      if (!g->initialized) return Value();
      uint8_t cr = a.size() > 0 ? static_cast<uint8_t>(std::clamp<int64_t>(a[0].as_int(), 0, 255)) : 0;
      uint8_t cg = a.size() > 1 ? static_cast<uint8_t>(std::clamp<int64_t>(a[1].as_int(), 0, 255)) : 0;
      uint8_t cb = a.size() > 2 ? static_cast<uint8_t>(std::clamp<int64_t>(a[2].as_int(), 0, 255)) : 0;
      for (size_t i = 0; i < g->rgb.size(); i += 3) {
        g->rgb[i] = cr; g->rgb[i + 1] = cg; g->rgb[i + 2] = cb;
      }
      return Value();
    });
    ligame_mod->entries["rect"] = fn_val([put_px](const auto& a) -> Value {
      if (a.size() < 7) return Value();
      int64_t x = a[0].as_int(), y = a[1].as_int(), w = a[2].as_int(), h = a[3].as_int();
      int64_t r = a[4].as_int(), gr = a[5].as_int(), b = a[6].as_int();
      for (int64_t py = y; py < y + h; ++py)
        for (int64_t px = x; px < x + w; ++px) put_px(px, py, r, gr, b);
      return Value();
    });
    ligame_mod->entries["rect_outline"] = fn_val([put_px](const auto& a) -> Value {
      if (a.size() < 7) return Value();
      int64_t x = a[0].as_int(), y = a[1].as_int(), w = a[2].as_int(), h = a[3].as_int();
      int64_t r = a[4].as_int(), gr = a[5].as_int(), b = a[6].as_int();
      for (int64_t px = x; px < x + w; ++px) { put_px(px, y, r, gr, b); put_px(px, y + h - 1, r, gr, b); }
      for (int64_t py = y; py < y + h; ++py) { put_px(x, py, r, gr, b); put_px(x + w - 1, py, r, gr, b); }
      return Value();
    });
    ligame_mod->entries["circle"] = fn_val([put_px](const auto& a) -> Value {
      if (a.size() < 6) return Value();
      int64_t cx = a[0].as_int(), cy = a[1].as_int(), rad = a[2].as_int();
      int64_t r = a[3].as_int(), gr = a[4].as_int(), b = a[5].as_int();
      int64_t r2 = rad * rad;
      for (int64_t dy = -rad; dy <= rad; ++dy)
        for (int64_t dx = -rad; dx <= rad; ++dx)
          if (dx * dx + dy * dy <= r2) put_px(cx + dx, cy + dy, r, gr, b);
      return Value();
    });
    ligame_mod->entries["line"] = fn_val([put_px](const auto& a) -> Value {
      if (a.size() < 7) return Value();
      int64_t x1 = a[0].as_int(), y1 = a[1].as_int(), x2 = a[2].as_int(), y2 = a[3].as_int();
      int64_t r = a[4].as_int(), gr = a[5].as_int(), b = a[6].as_int();
      int64_t dx = std::llabs(x2 - x1), sx = x1 < x2 ? 1 : -1;
      int64_t dy = -std::llabs(y2 - y1), sy = y1 < y2 ? 1 : -1;
      int64_t err = dx + dy;
      for (;;) {
        put_px(x1, y1, r, gr, b);
        if (x1 == x2 && y1 == y2) break;
        int64_t e2 = 2 * err;
        if (e2 >= dy) { err += dy; x1 += sx; }
        if (e2 <= dx) { err += dx; y1 += sy; }
      }
      return Value();
    });
    ligame_mod->entries["text"] = fn_val([put_px, glyph](const auto& a) -> Value {
      if (a.size() < 6) return Value();
      int64_t cx = a[0].as_int(), y = a[1].as_int();
      std::string msg = a[2].to_str();
      int64_t r = a[3].as_int(), gr = a[4].as_int(), b = a[5].as_int();
      for (char ch : msg) {
        const uint8_t* cols = glyph(ch);
        for (int c = 0; c < 5; ++c)
          for (int row = 0; row < 7; ++row)
            if ((cols[c] >> row) & 1) put_px(cx + c, y + row, r, gr, b);
        cx += 6;
      }
      return Value();
    });
    ligame_mod->entries["text_scaled"] = fn_val([put_px, glyph](const auto& a) -> Value {
      if (a.size() < 7) return Value();
      int64_t cx = a[0].as_int(), y = a[1].as_int();
      std::string msg = a[2].to_str();
      int64_t sc = std::max<int64_t>(1, std::min<int64_t>(a[3].as_int(), 12));
      int64_t r = a[4].as_int(), gr = a[5].as_int(), b = a[6].as_int();
      for (char ch : msg) {
        const uint8_t* cols = glyph(ch);
        for (int c = 0; c < 5; ++c)
          for (int row = 0; row < 7; ++row)
            if ((cols[c] >> row) & 1)
              for (int64_t sy = 0; sy < sc; ++sy)
                for (int64_t sx = 0; sx < sc; ++sx)
                  put_px(cx + c * sc + sx, y + row * sc + sy, r, gr, b);
        cx += 6 * sc;
      }
      return Value();
    });
    ligame_mod->entries["present"] = fn_val([g](const auto&) -> Value {
      if (!g->initialized) return Value();
#ifdef _WIN32
      if (g->hwnd && !g->headless) {
        MSG msg{};
        while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
          if (msg.message == WM_QUIT) g->open = false;
          TranslateMessage(&msg);
          DispatchMessageA(&msg);
        }
        if (g->hwnd && g->open && !IsIconic(g->hwnd)) {
          size_t px_count = static_cast<size_t>(g->width) * static_cast<size_t>(g->height);
          for (size_t i = 0; i < px_count; ++i) {
            g->bgra[i * 4 + 0] = g->rgb[i * 3 + 2];
            g->bgra[i * 4 + 1] = g->rgb[i * 3 + 1];
            g->bgra[i * 4 + 2] = g->rgb[i * 3 + 0];
            g->bgra[i * 4 + 3] = 255;
          }
          RECT cr{};
          int cw = g->width, ch = g->height;
          if (GetClientRect(g->hwnd, &cr)) {
            cw = std::max<int>(1, static_cast<int>(cr.right - cr.left));
            ch = std::max<int>(1, static_cast<int>(cr.bottom - cr.top));
          }
          HDC hdc = GetDC(g->hwnd);
          if (hdc) {
            BITMAPINFO bmi{};
            bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
            bmi.bmiHeader.biWidth = g->width;
            bmi.bmiHeader.biHeight = -g->height;
            bmi.bmiHeader.biPlanes = 1;
            bmi.bmiHeader.biBitCount = 32;
            bmi.bmiHeader.biCompression = BI_RGB;
            SetStretchBltMode(hdc, COLORONCOLOR);
            StretchDIBits(hdc, 0, 0, cw, ch, 0, 0, g->width, g->height,
                          g->bgra.data(), &bmi, DIB_RGB_COLORS, SRCCOPY);
            ReleaseDC(g->hwnd, hdc);
          }
        }
      }
#endif
      auto now = std::chrono::steady_clock::now();
      if (g->target_fps > 0 && !g->headless) {
        auto next_tp = g->last_tp + std::chrono::microseconds(1000000 / g->target_fps);
        if (now < next_tp) {
          std::this_thread::sleep_until(next_tp);
          now = std::chrono::steady_clock::now();
        }
      }
      double dt = std::chrono::duration<double>(now - g->last_tp).count();
      g->last_delta = dt > 0.0 ? dt : 0.001;
      g->current_fps = dt > 0.0001 ? 1.0 / dt : 60.0;
      g->last_tp = now;
      g->frame_count++;
      return Value();
    });
    ligame_mod->entries["close"] = fn_val([g](const auto&) -> Value {
      g->open = false;
#ifdef _WIN32
      if (g->hwnd) {
        HWND h = g->hwnd;
        g->hwnd = nullptr;
        DestroyWindow(h);
      }
#endif
      return Value();
    });
    ligame_mod->entries["save_frame"] = fn_val([g](const auto& a) -> Value {
      if (!g->initialized || a.empty()) return false;
      std::string p = a[0].to_str();
      std::ofstream ofs(p, std::ios::binary);
      if (!ofs) return false;
      if (p.size() >= 4 && p.substr(p.size() - 4) == ".bmp") {
        uint32_t row_bytes = static_cast<uint32_t>((g->width * 3 + 3) & ~3);
        uint32_t img_size = row_bytes * static_cast<uint32_t>(g->height);
        uint32_t file_size = 54 + img_size;
        uint8_t hdr[54]{};
        hdr[0] = 'B'; hdr[1] = 'M';
        std::memcpy(hdr + 2, &file_size, 4);
        uint32_t off = 54; std::memcpy(hdr + 10, &off, 4);
        uint32_t dib = 40; std::memcpy(hdr + 14, &dib, 4);
        int32_t w = g->width, h = g->height;
        std::memcpy(hdr + 18, &w, 4); std::memcpy(hdr + 22, &h, 4);
        uint16_t planes = 1, bpp = 24;
        std::memcpy(hdr + 26, &planes, 2); std::memcpy(hdr + 28, &bpp, 2);
        std::memcpy(hdr + 34, &img_size, 4);
        ofs.write(reinterpret_cast<const char*>(hdr), 54);
        std::vector<uint8_t> row(row_bytes, 0);
        for (int y = g->height - 1; y >= 0; --y) {
          for (int x = 0; x < g->width; ++x) {
            size_t idx = (static_cast<size_t>(y) * g->width + x) * 3;
            row[x * 3 + 0] = g->rgb[idx + 2];
            row[x * 3 + 1] = g->rgb[idx + 1];
            row[x * 3 + 2] = g->rgb[idx + 0];
          }
          ofs.write(reinterpret_cast<const char*>(row.data()), row_bytes);
        }
        return ofs.good();
      }
      ofs << "P6\n" << g->width << " " << g->height << "\n255\n";
      ofs.write(reinterpret_cast<const char*>(g->rgb.data()), static_cast<std::streamsize>(g->rgb.size()));
      return ofs.good();
    });
    ligame_mod->entries["key_down"] = fn_val([g](const auto& a) -> Value {
      if (a.empty()) return false;
      std::string k = a[0].to_str();
      for (char& ch : k) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
      if (g->mock_keys[k]) return true;
#ifdef _WIN32
      if (g->hwnd == nullptr || g->headless || GetForegroundWindow() == g->hwnd) {
        int vk = 0;
        if (k.size() == 1 && ((k[0] >= 'A' && k[0] <= 'Z') || (k[0] >= '0' && k[0] <= '9'))) vk = k[0];
        else if (k == "SPACE") vk = VK_SPACE;
        else if (k == "LEFT") vk = VK_LEFT;
        else if (k == "RIGHT") vk = VK_RIGHT;
        else if (k == "UP") vk = VK_UP;
        else if (k == "DOWN") vk = VK_DOWN;
        else if (k == "ESC" || k == "ESCAPE") vk = VK_ESCAPE;
        else if (k == "ENTER" || k == "RETURN") vk = VK_RETURN;
        else if (k == "SHIFT") vk = VK_SHIFT;
        else if (k == "CTRL" || k == "CONTROL") vk = VK_CONTROL;
        else if (k == "TAB") vk = VK_TAB;
        if (vk != 0 && (GetAsyncKeyState(vk) & 0x8000)) return true;
      }
#endif
      return false;
    });
    ligame_mod->entries["mock_key"] = fn_val([g](const auto& a) -> Value {
      if (a.size() >= 2) {
        std::string k = a[0].to_str();
        for (char& ch : k) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
        g->mock_keys[k] = a[1].truthy();
      }
      return Value();
    });
    ligame_mod->entries["mouse_x"] = fn_val([g](const auto&) -> Value { return g->mouse_x; });
    ligame_mod->entries["mouse_y"] = fn_val([g](const auto&) -> Value { return g->mouse_y; });
    ligame_mod->entries["mouse_down"] = fn_val([g](const auto& a) -> Value {
      std::string b = a.empty() ? "LEFT" : a[0].to_str();
      for (char& ch : b) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
      if (b == "RIGHT") return g->mouse_right;
      return g->mouse_left;
    });
    ligame_mod->entries["collide_rect"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 8) return false;
      int64_t x1 = a[0].as_int(), y1 = a[1].as_int(), w1 = a[2].as_int(), h1 = a[3].as_int();
      int64_t x2 = a[4].as_int(), y2 = a[5].as_int(), w2 = a[6].as_int(), h2 = a[7].as_int();
      return (x1 < x2 + w2 && x1 + w1 > x2 && y1 < y2 + h2 && y1 + h1 > y2);
    });
    ligame_mod->entries["collide_circle"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 6) return false;
      double dx = a[0].as_double() - a[3].as_double();
      double dy = a[1].as_double() - a[4].as_double();
      double sr = a[2].as_double() + a[5].as_double();
      return (dx * dx + dy * dy) <= sr * sr;
    });
    ligame_mod->entries["fps"] = fn_val([g](const auto&) -> Value { return g->current_fps; });
    ligame_mod->entries["delta"] = fn_val([g](const auto&) -> Value { return g->last_delta; });
    ligame_mod->entries["frame_count"] = fn_val([g](const auto&) -> Value { return g->frame_count; });
    ligame_mod->entries["width"] = fn_val([g](const auto&) -> Value { return static_cast<int64_t>(g->width); });
    ligame_mod->entries["height"] = fn_val([g](const auto&) -> Value { return static_cast<int64_t>(g->height); });
    root->vars["ligame"] = ligame_mod;

    // ---- crypto ----
    auto crypto_mod = make_module();
    crypto_mod->entries["sha256"] = fn_val([](const auto& a) -> Value {
      static const uint32_t k[64] = {
          0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
          0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
          0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
          0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
          0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
          0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
          0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
          0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
      auto rotr = [](uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); };
      uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                       0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
      std::string in = a.empty() ? "" : a[0].to_str();
      std::vector<uint8_t> data(in.begin(), in.end());
      uint64_t bl = static_cast<uint64_t>(data.size()) * 8;
      data.push_back(0x80);
      while ((data.size() % 64) != 56) data.push_back(0);
      for (int i = 7; i >= 0; --i) data.push_back(static_cast<uint8_t>((bl >> (i * 8)) & 0xFF));
      for (size_t off = 0; off < data.size(); off += 64) {
        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i)
          w[i] = (static_cast<uint32_t>(data[off + i * 4]) << 24) |
                 (static_cast<uint32_t>(data[off + i * 4 + 1]) << 16) |
                 (static_cast<uint32_t>(data[off + i * 4 + 2]) << 8) |
                 static_cast<uint32_t>(data[off + i * 4 + 3]);
        for (int i = 16; i < 64; ++i) {
          uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
          uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
          w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t A = h[0], B = h[1], C = h[2], D = h[3], E = h[4], F = h[5], G = h[6], H = h[7];
        for (int i = 0; i < 64; ++i) {
          uint32_t S1 = rotr(E, 6) ^ rotr(E, 11) ^ rotr(E, 25);
          uint32_t ch = (E & F) ^ ((~E) & G);
          uint32_t t1 = H + S1 + ch + k[i] + w[i];
          uint32_t S0 = rotr(A, 2) ^ rotr(A, 13) ^ rotr(A, 22);
          uint32_t maj = (A & B) ^ (A & C) ^ (B & C);
          uint32_t t2 = S0 + maj;
          H = G; G = F; F = E; E = D + t1; D = C; C = B; B = A; A = t1 + t2;
        }
        h[0] += A; h[1] += B; h[2] += C; h[3] += D;
        h[4] += E; h[5] += F; h[6] += G; h[7] += H;
      }
      std::ostringstream oss;
      oss << std::hex << std::setfill('0');
      for (uint32_t v : h) oss << std::setw(8) << v;
      return oss.str();
    });
    crypto_mod->entries["b64_encode"] = fn_val([](const auto& a) -> Value {
      static const char* tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
      std::string in = a.empty() ? "" : a[0].to_str(), out;
      int val = 0, valb = -6;
      for (unsigned char c : in) {
        val = (val << 8) + c; valb += 8;
        while (valb >= 0) { out.push_back(tbl[(val >> valb) & 0x3F]); valb -= 6; }
      }
      if (valb > -6) out.push_back(tbl[((val << 8) >> (valb + 8)) & 0x3F]);
      while (out.size() % 4) out.push_back('=');
      return out;
    });
    crypto_mod->entries["b64_decode"] = fn_val([](const auto& a) -> Value {
      static const int T[256] = {
          -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
          -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
          -1,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
          -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
          -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
          -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
          -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
          -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1};
      std::string in = a.empty() ? "" : a[0].to_str(), out;
      int val = 0, valb = -8;
      for (unsigned char c : in) {
        if (T[c] == -1) break;
        val = (val << 6) + T[c]; valb += 6;
        if (valb >= 0) { out.push_back(static_cast<char>((val >> valb) & 0xFF)); valb -= 8; }
      }
      return out;
    });
    crypto_mod->entries["hex_encode"] = fn_val([](const auto& a) -> Value {
      std::string in = a.empty() ? "" : a[0].to_str();
      std::ostringstream oss;
      oss << std::hex << std::setfill('0');
      for (unsigned char c : in) oss << std::setw(2) << static_cast<int>(c);
      return oss.str();
    });
    root->vars["crypto"] = crypto_mod;

    // ---- path ----
    auto path_mod = make_module();
    path_mod->entries["join"] = fn_val([](const auto& a) -> Value {
      if (a.size() < 2) return a.empty() ? std::string("") : a[0].to_str();
      return (fs::path(a[0].to_str()) / fs::path(a[1].to_str())).lexically_normal().string();
    });
    path_mod->entries["basename"] = fn_val([](const auto& a) -> Value {
      return a.empty() ? std::string("") : fs::path(a[0].to_str()).filename().string();
    });
    path_mod->entries["dirname"] = fn_val([](const auto& a) -> Value {
      return a.empty() ? std::string("") : fs::path(a[0].to_str()).parent_path().string();
    });
    path_mod->entries["ext"] = fn_val([](const auto& a) -> Value {
      return a.empty() ? std::string("") : fs::path(a[0].to_str()).extension().string();
    });
    root->vars["path"] = path_mod;
  }

  Program load_file(const std::string& fpath, const std::shared_ptr<Env>& root, std::string& out_src) {
    std::ifstream ifs(fpath, std::ios::binary);
    if (!ifs) {
      throw LxDiagnostic("FileNotFoundError", "cannot open file '" + fpath + "'", fpath, 1, 1, 1,
                         "Check that the file path is spelled correctly.");
    }
    std::ostringstream oss; oss << ifs.rdbuf();
    out_src = oss.str();
    current_file = fpath;
    auto tokens = tokenize(out_src, fpath);
    Program prog = Parser(tokens, fpath).parse_program();
    validate_package(prog, fpath);

    std::string bdir = parent_dir(fpath);
    for (const auto& imp : prog.imports) {
      std::string joined;
      for (size_t i = 0; i < imp.size(); ++i) { if (i) joined += "."; joined += imp[i]; }
      if (joined == "math" || joined == "io" || joined == "gc" || joined == "str" || joined == "sys" ||
          joined == "random" || joined == "time" || joined == "os" || joined == "json" ||
          joined == "http" || joined == "ligame" || joined == "crypto" || joined == "path") continue;
      std::string rel;
      for (size_t i = 0; i < imp.size(); ++i) { if (i) rel += "/"; rel += imp[i]; }
      rel += ".lx";
      for (const std::string& cand : {bdir + "/" + rel, parent_dir(bdir) + "/" + rel, rel}) {
        std::ifstream test_if(cand);
        if (test_if.good()) {
          if (visited.insert(cand).second) {
            std::string sub_src;
            Program sub = load_file(cand, root, sub_src);
            exec_block(sub.top_stmts, root);
          }
          break;
        }
      }
    }

    for (const auto& e : prog.enums) {
      auto m = std::make_shared<LxMap>();
      for (size_t i = 0; i < e.variants.size(); ++i) m->entries[e.variants[i]] = static_cast<int64_t>(i);
      root->vars[e.name] = m;
    }
    for (const auto& c : prog.classes) classes[c.name] = c;
    for (const auto& f : prog.functions) functions[f.name] = f;
    return prog;
  }

  void exec_block(const std::vector<StmtPtr>& stmts, const std::shared_ptr<Env>& env) {
    for (const auto& s : stmts) exec_stmt(s, env);
  }

  void exec_stmt(const StmtPtr& s, const std::shared_ptr<Env>& env) {
    switch (s->kind) {
      case Stmt::VAR_DECL: {
        env->vars[s->name] = s->expr ? eval(s->expr, env) : Value();
        break;
      }
      case Stmt::ASSIGN: {
        Value rhs = eval(s->expr2, env);
        auto apply = [&](const Value& cur) -> Value {
          if (s->op == Tok::K_ASSIGN) return rhs;
          if (s->op == Tok::K_PLUS_EQ) {
            if (cur.is_str() || rhs.is_str()) return Value(cur.to_str() + rhs.to_str());
            return (cur.is_float() || rhs.is_float()) ? Value(cur.as_double() + rhs.as_double()) : Value(cur.as_int() + rhs.as_int());
          }
          if (s->op == Tok::K_MINUS_EQ) return (cur.is_float() || rhs.is_float()) ? Value(cur.as_double() - rhs.as_double()) : Value(cur.as_int() - rhs.as_int());
          if (s->op == Tok::K_STAR_EQ) return (cur.is_float() || rhs.is_float()) ? Value(cur.as_double() * rhs.as_double()) : Value(cur.as_int() * rhs.as_int());
          if (s->op == Tok::K_SLASH_EQ) {
            if (rhs.as_double() == 0.0) throw ThrowSig{"Division by zero"};
            return (cur.is_float() || rhs.is_float()) ? Value(cur.as_double() / rhs.as_double()) : Value(cur.as_int() / rhs.as_int());
          }
          return Value(cur.as_int() % rhs.as_int());
        };
        if (s->expr->kind == Expr::IDENT) {
          auto owner = env->find(s->expr->sval);
          if (!owner) throw LxDiagnostic("NameError", "name '" + s->expr->sval + "' is not defined", current_file, s->line, s->col, static_cast<int>(s->expr->sval.size()));
          owner->vars[s->expr->sval] = apply(owner->vars[s->expr->sval]);
        } else if (s->expr->kind == Expr::MEMBER) {
          Value obj = eval(s->expr->a, env);
          if (std::holds_alternative<std::shared_ptr<LxInstance>>(obj.v)) {
            auto inst = std::get<std::shared_ptr<LxInstance>>(obj.v);
            inst->fields[s->expr->sval] = apply(inst->fields[s->expr->sval]);
          } else if (std::holds_alternative<std::shared_ptr<LxMap>>(obj.v)) {
            auto mp = std::get<std::shared_ptr<LxMap>>(obj.v);
            mp->entries[s->expr->sval] = apply(mp->entries[s->expr->sval]);
          }
        } else if (s->expr->kind == Expr::INDEX) {
          Value cont = eval(s->expr->a, env);
          Value idx = eval(s->expr->b, env);
          if (std::holds_alternative<std::shared_ptr<LxArray>>(cont.v)) {
            auto arr = std::get<std::shared_ptr<LxArray>>(cont.v);
            int64_t ii = idx.as_int();
            if (ii < 0 || ii >= static_cast<int64_t>(arr->items.size())) throw ThrowSig{"Array index out of bounds"};
            arr->items[ii] = apply(arr->items[ii]);
          } else if (std::holds_alternative<std::shared_ptr<LxMap>>(cont.v)) {
            auto mp = std::get<std::shared_ptr<LxMap>>(cont.v);
            std::string k = idx.to_str();
            mp->entries[k] = apply(mp->entries[k]);
          }
        }
        break;
      }
      case Stmt::RETURN: throw ReturnSig{s->expr ? eval(s->expr, env) : Value()};
      case Stmt::THROW: throw ThrowSig{eval(s->expr, env).to_str()};
      case Stmt::BREAK: throw BreakSig{};
      case Stmt::CONTINUE: throw ContinueSig{};
      case Stmt::TRY: {
        try {
          exec_block(s->body, std::make_shared<Env>(env));
        } catch (const ThrowSig& t) {
          auto cenv = std::make_shared<Env>(env);
          cenv->vars[s->name] = Value(t.msg);
          exec_block(s->else_body, cenv);
        }
        break;
      }
      case Stmt::IF: {
        if (eval(s->expr, env).truthy()) exec_block(s->body, std::make_shared<Env>(env));
        else if (!s->else_body.empty()) exec_block(s->else_body, std::make_shared<Env>(env));
        break;
      }
      case Stmt::MATCH: {
        Value subj = eval(s->expr, env);
        bool done = false;
        for (const auto& c : s->cases) {
          Value pat = eval(c.pat, env);
          if (subj.to_str() == pat.to_str() && subj.v.index() == pat.v.index()) {
            exec_block(c.body, std::make_shared<Env>(env));
            done = true;
            break;
          }
        }
        if (!done && !s->else_body.empty()) exec_block(s->else_body, std::make_shared<Env>(env));
        break;
      }
      case Stmt::WHILE: {
        while (eval(s->expr, env).truthy()) {
          try { exec_block(s->body, std::make_shared<Env>(env)); }
          catch (const BreakSig&) { break; }
          catch (const ContinueSig&) { continue; }
        }
        break;
      }
      case Stmt::FOR: {
        auto lenv = std::make_shared<Env>(env);
        if (s->init_stmt) exec_stmt(s->init_stmt, lenv);
        while (!s->expr || eval(s->expr, lenv).truthy()) {
          try { exec_block(s->body, std::make_shared<Env>(lenv)); }
          catch (const BreakSig&) { break; }
          catch (const ContinueSig&) { if (s->step_stmt) exec_stmt(s->step_stmt, lenv); continue; }
          if (s->step_stmt) exec_stmt(s->step_stmt, lenv);
        }
        break;
      }
      case Stmt::FOR_RANGE: {
        int64_t start = eval(s->expr, env).as_int();
        int64_t end = eval(s->expr2, env).as_int();
        for (int64_t v = start; v < end; ++v) {
          auto lenv = std::make_shared<Env>(env);
          lenv->vars[s->name] = v;
          try { exec_block(s->body, lenv); }
          catch (const BreakSig&) { break; }
          catch (const ContinueSig&) { continue; }
        }
        break;
      }
      case Stmt::FOR_IN: {
        Value col = eval(s->expr, env);
        if (std::holds_alternative<std::shared_ptr<LxArray>>(col.v)) {
          for (const auto& item : std::get<std::shared_ptr<LxArray>>(col.v)->items) {
            auto lenv = std::make_shared<Env>(env);
            lenv->vars[s->name] = item;
            try { exec_block(s->body, lenv); }
            catch (const BreakSig&) { break; }
            catch (const ContinueSig&) { continue; }
          }
        } else if (std::holds_alternative<std::shared_ptr<LxMap>>(col.v)) {
          for (const auto& [k, _] : std::get<std::shared_ptr<LxMap>>(col.v)->entries) {
            auto lenv = std::make_shared<Env>(env);
            lenv->vars[s->name] = Value(k);
            try { exec_block(s->body, lenv); }
            catch (const BreakSig&) { break; }
            catch (const ContinueSig&) { continue; }
          }
        }
        break;
      }
      case Stmt::EXPR_STMT: eval(s->expr, env); break;
    }
  }

  Value call_fn(const FnDecl& fn, const std::vector<Value>& args, const std::shared_ptr<Env>& root_env,
                const std::shared_ptr<LxInstance>& self) {
    auto fenv = std::make_shared<Env>(root_env);
    if (self) fenv->vars["this"] = self;
    for (size_t i = 0; i < fn.params.size(); ++i) {
      fenv->vars[fn.params[i]] = (i < args.size()) ? args[i] : Value();
    }
    try { exec_block(fn.body, fenv); }
    catch (const ReturnSig& r) { return r.val; }
    return Value();
  }

  std::shared_ptr<Env> root_of(std::shared_ptr<Env> e) {
    while (e->parent) e = e->parent;
    return e;
  }

  Value eval(const ExprPtr& e, const std::shared_ptr<Env>& env) {
    switch (e->kind) {
      case Expr::LIT_INT: return e->ival;
      case Expr::LIT_FLOAT: return e->fval;
      case Expr::LIT_STR: return e->sval;
      case Expr::LIT_BOOL: return e->bval;
      case Expr::LIT_NULL: return Value();
      case Expr::THIS: {
        auto own = env->find("this");
        if (!own) throw LxDiagnostic("NameError", "'this' used outside of a class method", current_file, e->line, e->col, 4);
        return own->vars["this"];
      }
      case Expr::IDENT: {
        if (auto own = env->find(e->sval)) return own->vars[e->sval];
        if (functions.count(e->sval)) {
          auto r = root_of(env);
          FnDecl fn = functions[e->sval];
          return fn_val([this, fn, r](const std::vector<Value>& args) { return call_fn(fn, args, r, nullptr); });
        }
        std::string best;
        int best_d = 3;
        for (const auto& cand : env->all_names()) {
          int d = edit_distance(e->sval, cand);
          if (d < best_d) { best_d = d; best = cand; }
        }
        std::string hint = best.empty() ? "Declare the variable before using it." : "Did you mean '" + best + "'?";
        throw LxDiagnostic("NameError", "name '" + e->sval + "' is not defined", current_file, e->line, e->col, static_cast<int>(e->sval.size()), hint);
      }
      case Expr::ARRAY: {
        auto arr = std::make_shared<LxArray>();
        for (const auto& it : e->list) arr->items.push_back(eval(it, env));
        tracked_arrays.push_back(arr);
        return arr;
      }
      case Expr::MAP: {
        auto mp = std::make_shared<LxMap>();
        for (const auto& [k, v] : e->entries) mp->entries[eval(k, env).to_str()] = eval(v, env);
        tracked_maps.push_back(mp);
        return mp;
      }
      case Expr::INDEX: {
        Value c = eval(e->a, env);
        Value k = eval(e->b, env);
        if (std::holds_alternative<std::shared_ptr<LxArray>>(c.v)) {
          auto arr = std::get<std::shared_ptr<LxArray>>(c.v);
          int64_t idx = k.as_int();
          if (idx < 0 || idx >= static_cast<int64_t>(arr->items.size())) throw ThrowSig{"Array index out of bounds"};
          return arr->items[idx];
        }
        if (std::holds_alternative<std::shared_ptr<LxMap>>(c.v)) {
          auto mp = std::get<std::shared_ptr<LxMap>>(c.v);
          auto it = mp->entries.find(k.to_str());
          return it != mp->entries.end() ? it->second : Value();
        }
        if (c.is_str()) {
          const std::string& s = std::get<std::string>(c.v);
          int64_t idx = k.as_int();
          if (idx < 0 || idx >= static_cast<int64_t>(s.size())) return std::string("");
          return std::string(1, s[static_cast<size_t>(idx)]);
        }
        throw LxDiagnostic("TypeError", "object is not indexable", current_file, e->line, e->col);
      }
      case Expr::MEMBER: {
        Value obj = eval(e->a, env);
        if (obj.is_str()) {
          std::string s = std::get<std::string>(obj.v);
          if (e->sval == "len") return fn_val([s](const auto&) -> Value { return static_cast<int64_t>(s.size()); });
          if (e->sval == "upper") return fn_val([s](const auto&) -> Value { std::string r = s; for (char& ch : r) ch = std::toupper(static_cast<unsigned char>(ch)); return r; });
          if (e->sval == "lower") return fn_val([s](const auto&) -> Value { std::string r = s; for (char& ch : r) ch = std::tolower(static_cast<unsigned char>(ch)); return r; });
          if (e->sval == "trim") return fn_val([s](const auto&) -> Value {
            size_t a = 0, b = s.size();
            while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) a++;
            while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) b--;
            return s.substr(a, b - a);
          });
          if (e->sval == "contains") return fn_val([s](const auto& args) -> Value { return s.find(args[0].to_str()) != std::string::npos; });
          if (e->sval == "starts_with") return fn_val([s](const auto& args) -> Value {
            std::string p = args[0].to_str(); return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
          });
          if (e->sval == "ends_with") return fn_val([s](const auto& args) -> Value {
            std::string p = args[0].to_str(); return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
          });
          if (e->sval == "replace") return fn_val([s](const auto& args) -> Value {
            std::string from = args[0].to_str(), to = args[1].to_str(), res = s;
            if (!from.empty()) {
              size_t p = 0;
              while ((p = res.find(from, p)) != std::string::npos) { res.replace(p, from.size(), to); p += to.size(); }
            }
            return res;
          });
          if (e->sval == "substr") return fn_val([s](const auto& args) -> Value {
            int64_t st = args[0].as_int(), ln = args[1].as_int();
            if (st < 0 || ln <= 0 || st >= static_cast<int64_t>(s.size())) return std::string("");
            return s.substr(st, ln);
          });
          if (e->sval == "index_of") return fn_val([s](const auto& args) -> Value {
            size_t p = s.find(args.empty() ? "" : args[0].to_str());
            return p == std::string::npos ? int64_t(-1) : static_cast<int64_t>(p);
          });
          if (e->sval == "repeat") return fn_val([s](const auto& args) -> Value {
            int64_t n = args.empty() ? 0 : args[0].as_int();
            std::string r;
            for (int64_t i = 0; i < n; ++i) r += s;
            return r;
          });
          if (e->sval == "char_at") return fn_val([s](const auto& args) -> Value {
            int64_t i = args.empty() ? 0 : args[0].as_int();
            if (i < 0 || i >= static_cast<int64_t>(s.size())) return std::string("");
            return std::string(1, s[static_cast<size_t>(i)]);
          });
          if (e->sval == "split") return fn_val([this, s](const auto& args) -> Value {
            std::string sep = args[0].to_str();
            auto arr = std::make_shared<LxArray>();
            if (sep.empty()) { for (char c : s) arr->items.push_back(std::string(1, c)); }
            else {
              size_t start = 0, pos;
              while ((pos = s.find(sep, start)) != std::string::npos) {
                arr->items.push_back(s.substr(start, pos - start));
                start = pos + sep.size();
              }
              arr->items.push_back(s.substr(start));
            }
            tracked_arrays.push_back(arr);
            return arr;
          });
        }
        if (std::holds_alternative<std::shared_ptr<LxArray>>(obj.v)) {
          auto arr = std::get<std::shared_ptr<LxArray>>(obj.v);
          if (e->sval == "len") return fn_val([arr](const auto&) -> Value { return static_cast<int64_t>(arr->items.size()); });
          if (e->sval == "push") return fn_val([arr](const auto& args) -> Value { arr->items.push_back(args[0]); return Value(); });
          if (e->sval == "pop") return fn_val([arr](const auto&) -> Value {
            if (arr->items.empty()) return Value();
            Value back = arr->items.back(); arr->items.pop_back(); return back;
          });
          if (e->sval == "reverse") return fn_val([arr](const auto&) -> Value { std::reverse(arr->items.begin(), arr->items.end()); return Value(); });
          if (e->sval == "clear") return fn_val([arr](const auto&) -> Value { arr->items.clear(); return Value(); });
          if (e->sval == "index_of") return fn_val([arr](const auto& args) -> Value {
            std::string target = args.empty() ? "" : args[0].to_str();
            for (size_t i = 0; i < arr->items.size(); ++i) if (arr->items[i].to_str() == target) return static_cast<int64_t>(i);
            return int64_t(-1);
          });
          if (e->sval == "slice") return fn_val([this, arr](const auto& args) -> Value {
            int64_t sz = static_cast<int64_t>(arr->items.size());
            int64_t st = args.size() > 0 ? std::clamp<int64_t>(args[0].as_int(), 0, sz) : 0;
            int64_t en = args.size() > 1 ? std::clamp<int64_t>(args[1].as_int(), st, sz) : sz;
            auto out = std::make_shared<LxArray>();
            for (int64_t i = st; i < en; ++i) out->items.push_back(arr->items[static_cast<size_t>(i)]);
            tracked_arrays.push_back(out);
            return out;
          });
          if (e->sval == "contains") return fn_val([arr](const auto& args) -> Value {
            std::string target = args[0].to_str();
            for (const auto& x : arr->items) if (x.to_str() == target) return true;
            return false;
          });
          if (e->sval == "join") return fn_val([arr](const auto& args) -> Value {
            std::string sep = args.empty() ? "" : args[0].to_str();
            std::string out;
            for (size_t i = 0; i < arr->items.size(); ++i) { if (i) out += sep; out += arr->items[i].to_str(); }
            return out;
          });
        }
        if (std::holds_alternative<std::shared_ptr<LxMap>>(obj.v)) {
          auto mp = std::get<std::shared_ptr<LxMap>>(obj.v);
          if (!mp->is_module) {
            if (e->sval == "len") return fn_val([mp](const auto&) -> Value { return static_cast<int64_t>(mp->entries.size()); });
            if (e->sval == "has") return fn_val([mp](const auto& args) -> Value { return mp->entries.count(args[0].to_str()) > 0; });
            if (e->sval == "remove") return fn_val([mp](const auto& args) -> Value { mp->entries.erase(args[0].to_str()); return Value(); });
            if (e->sval == "clear") return fn_val([mp](const auto&) -> Value { mp->entries.clear(); return Value(); });
            if (e->sval == "get") return fn_val([mp](const auto& args) -> Value {
              if (args.empty()) return Value();
              auto it = mp->entries.find(args[0].to_str());
              if (it != mp->entries.end()) return it->second;
              return args.size() > 1 ? args[1] : Value();
            });
            if (e->sval == "keys") return fn_val([this, mp](const auto&) -> Value {
              auto arr = std::make_shared<LxArray>();
              for (const auto& [k, _] : mp->entries) arr->items.push_back(k);
              tracked_arrays.push_back(arr);
              return arr;
            });
            if (e->sval == "values") return fn_val([this, mp](const auto&) -> Value {
              auto arr = std::make_shared<LxArray>();
              for (const auto& [_, v] : mp->entries) arr->items.push_back(v);
              tracked_arrays.push_back(arr);
              return arr;
            });
          }
          auto it = mp->entries.find(e->sval);
          if (it != mp->entries.end()) return it->second;
          throw LxDiagnostic("AttributeError", "module/map has no member '" + e->sval + "'", current_file, e->line, e->col, static_cast<int>(e->sval.size()));
        }
        if (std::holds_alternative<std::shared_ptr<LxInstance>>(obj.v)) {
          auto inst = std::get<std::shared_ptr<LxInstance>>(obj.v);
          auto cit = classes.find(inst->cls_name);
          if (cit != classes.end()) {
            auto mit = cit->second.methods.find(e->sval);
            if (mit != cit->second.methods.end()) {
              FnDecl m = mit->second;
              auto r = root_of(env);
              return fn_val([this, m, r, inst](const std::vector<Value>& args) { return call_fn(m, args, r, inst); });
            }
          }
          if (inst->fields.count(e->sval)) return inst->fields[e->sval];
          throw LxDiagnostic("AttributeError", "'" + inst->cls_name + "' has no attribute '" + e->sval + "'", current_file, e->line, e->col, static_cast<int>(e->sval.size()));
        }
        throw LxDiagnostic("AttributeError", "cannot access member '" + e->sval + "'", current_file, e->line, e->col);
      }
      case Expr::NEW: {
        if (!classes.count(e->sval)) throw LxDiagnostic("NameError", "class '" + e->sval + "' is not defined", current_file, e->line, e->col, static_cast<int>(e->sval.size()));
        const auto& cls = classes[e->sval];
        auto inst = std::make_shared<LxInstance>();
        inst->cls_name = cls.name;
        for (const auto& f : cls.fields) inst->fields[f] = Value();
        tracked_insts.push_back(inst);
        std::vector<Value> args;
        for (const auto& a : e->list) args.push_back(eval(a, env));
        if (cls.methods.count("init")) call_fn(cls.methods.at("init"), args, root_of(env), inst);
        return inst;
      }
      case Expr::CALL: {
        std::vector<Value> args;
        for (const auto& a : e->list) args.push_back(eval(a, env));
        Value callee = eval(e->a, env);
        if (!std::holds_alternative<std::shared_ptr<LxCallable>>(callee.v)) {
          throw LxDiagnostic("TypeError", "'" + callee.to_str() + "' is not callable", current_file, e->line, e->col);
        }
        return std::get<std::shared_ptr<LxCallable>>(callee.v)->fn(args);
      }
      case Expr::UNARY: {
        Value v = eval(e->a, env);
        if (e->op == Tok::K_MINUS) return v.is_float() ? Value(-v.as_double()) : Value(-v.as_int());
        return Value(!v.truthy());
      }
      case Expr::TERNARY:
        return eval(e->a, env).truthy() ? eval(e->b, env) : eval(e->c, env);
      case Expr::BIN: {
        if (e->op == Tok::K_AND) return Value(eval(e->a, env).truthy() && eval(e->b, env).truthy());
        if (e->op == Tok::K_OR) return Value(eval(e->a, env).truthy() || eval(e->b, env).truthy());
        Value l = eval(e->a, env), r = eval(e->b, env);
        switch (e->op) {
          case Tok::K_PLUS:
            if (l.is_str() || r.is_str()) return Value(l.to_str() + r.to_str());
            return (l.is_float() || r.is_float()) ? Value(l.as_double() + r.as_double()) : Value(l.as_int() + r.as_int());
          case Tok::K_MINUS: return (l.is_float() || r.is_float()) ? Value(l.as_double() - r.as_double()) : Value(l.as_int() - r.as_int());
          case Tok::K_STAR: return (l.is_float() || r.is_float()) ? Value(l.as_double() * r.as_double()) : Value(l.as_int() * r.as_int());
          case Tok::K_SLASH:
            if (r.as_double() == 0.0) throw ThrowSig{"Division by zero"};
            return (l.is_float() || r.is_float()) ? Value(l.as_double() / r.as_double()) : Value(l.as_int() / r.as_int());
          case Tok::K_PERCENT: return Value(l.as_int() % r.as_int());
          case Tok::K_POW:
            return (l.is_float() || r.is_float()) ? Value(std::pow(l.as_double(), r.as_double())) : Value(static_cast<int64_t>(std::llround(std::pow(l.as_double(), r.as_double()))));
          case Tok::K_EQ: return Value(values_equal(l, r));
          case Tok::K_NEQ: return Value(!values_equal(l, r));
          case Tok::K_LT: return Value(l.as_double() < r.as_double());
          case Tok::K_LTE: return Value(l.as_double() <= r.as_double());
          case Tok::K_GT: return Value(l.as_double() > r.as_double());
          case Tok::K_GTE: return Value(l.as_double() >= r.as_double());
          default: return Value();
        }
      }
    }
    return Value();
  }

public:
  int run(const std::string& fpath) {
    std::string src;
    try {
      auto root = std::make_shared<Env>();
      install_stdlib(root);
      visited.insert(fpath);
      Program prog = load_file(fpath, root, src);
      exec_block(prog.top_stmts, root);
      if (functions.count("main")) {
        call_fn(functions["main"], {}, root, nullptr);
      }
      return 0;
    } catch (const LxDiagnostic& err) {
      std::string err_src = src;
      if (err.file != fpath) {
        std::ifstream ifs(err.file, std::ios::binary);
        if (ifs) { std::ostringstream oss; oss << ifs.rdbuf(); err_src = oss.str(); }
      }
      print_diagnostic(err, err_src);
      return 1;
    } catch (const ThrowSig& t) {
      std::cerr << "  File \"" << current_file << "\"\nRuntimeError: " << t.msg << "\n";
      return 1;
    }
  }
};

} // namespace lx

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: lx-fast run <class.lx>\n";
    return 1;
  }
  std::string cmd = argv[1];
  if (cmd == "version" || cmd == "--version" || cmd == "-v") {
    std::cout << "lityx (lx-fast) 1.0.0\n";
    return 0;
  }
  if ((cmd == "run" || cmd == "check") && argc >= 3) {
    std::string fpath = argv[2];
    std::ifstream probe(fpath);
    if (!probe.good() && fpath.find('.') == std::string::npos) {
      std::string alt = fpath + ".lx";
      if (std::ifstream(alt).good()) fpath = alt;
    }
    if (cmd == "check") {
      std::ifstream ifs(fpath, std::ios::binary);
      if (!ifs) { std::cerr << "FileNotFoundError: cannot open '" << fpath << "'\n"; return 1; }
      std::ostringstream oss; oss << ifs.rdbuf();
      std::string src = oss.str();
      try {
        auto toks = lx::tokenize(src, fpath);
        auto prog = lx::Parser(toks, fpath).parse_program();
        std::string stem = lx::file_stem(fpath);
        if (prog.package_path.empty() || prog.package_path.back() != stem) {
          throw lx::LxDiagnostic("PackageError", "package name does not match file '" + stem + ".lx'", fpath, prog.pkg_line, prog.pkg_col, 1, "Add 'package " + stem + ";' at the top.");
        }
        std::cout << "OK: " << fpath << "\n";
        return 0;
      } catch (const lx::LxDiagnostic& err) {
        lx::print_diagnostic(err, src);
        return 1;
      }
    }
    lx::VM vm;
    return vm.run(fpath);
  }
  std::cerr << "Unknown command: " << cmd << "\n";
  return 1;
}
