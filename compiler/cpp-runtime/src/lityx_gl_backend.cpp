#include "lityx_gl_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

// Zero-dependency OpenGL 3.3 Core definitions & dynamic loader (uses built-in opengl32.dll + gdi32.dll)
#ifndef APIENTRY
#define APIENTRY __stdcall
#endif
#ifndef WINGDIAPI
#define WINGDIAPI __declspec(dllimport)
#endif

typedef unsigned int   GLenum;
typedef unsigned char  GLboolean;
typedef unsigned int   GLbitfield;
typedef void           GLvoid;
typedef signed char    GLbyte;
typedef short          GLshort;
typedef int            GLint;
typedef unsigned char  GLubyte;
typedef unsigned short GLushort;
typedef unsigned int   GLuint;
typedef int            GLsizei;
typedef float          GLfloat;
typedef double         GLdouble;
typedef char           GLchar;
typedef ptrdiff_t      GLintptr;
typedef ptrdiff_t      GLsizeiptr;

// Core GL constants
constexpr GLenum LX_GL_FALSE                          = 0;
constexpr GLenum LX_GL_TRUE                           = 1;
constexpr GLenum LX_GL_TRIANGLES                      = 0x0004;
constexpr GLenum LX_GL_LINES                          = 0x0001;
constexpr GLenum LX_GL_DEPTH_BUFFER_BIT               = 0x00000100;
constexpr GLenum LX_GL_COLOR_BUFFER_BIT               = 0x00004000;
constexpr GLenum LX_GL_LESS                           = 0x0201;
constexpr GLenum LX_GL_LEQUAL                         = 0x0203;
constexpr GLenum LX_GL_SRC_ALPHA                      = 0x0302;
constexpr GLenum LX_GL_ONE_MINUS_SRC_ALPHA            = 0x0303;
constexpr GLenum LX_GL_FRONT_AND_BACK                 = 0x0408;
constexpr GLenum LX_GL_BACK                           = 0x0405;
constexpr GLenum LX_GL_CULL_FACE                      = 0x0B44;
constexpr GLenum LX_GL_DEPTH_TEST                     = 0x0B71;
constexpr GLenum LX_GL_BLEND                          = 0x0BE2;
constexpr GLenum LX_GL_CCW                            = 0x0901;
constexpr GLenum LX_GL_LINE                           = 0x1B01;
constexpr GLenum LX_GL_FILL                           = 0x1B02;
constexpr GLenum LX_GL_TEXTURE_2D                     = 0x0DE1;
constexpr GLenum LX_GL_TEXTURE_2D_MULTISAMPLE         = 0x9100;
constexpr GLenum LX_GL_TEXTURE0                       = 0x84C0;
constexpr GLenum LX_GL_TEXTURE1                       = 0x84C1;
constexpr GLenum LX_GL_TEXTURE2                       = 0x84C2;
constexpr GLenum LX_GL_TEXTURE_MAG_FILTER             = 0x2800;
constexpr GLenum LX_GL_TEXTURE_MIN_FILTER             = 0x2801;
constexpr GLenum LX_GL_TEXTURE_WRAP_S                 = 0x2802;
constexpr GLenum LX_GL_TEXTURE_WRAP_T                 = 0x2803;
constexpr GLenum LX_GL_NEAREST                        = 0x2600;
constexpr GLenum LX_GL_LINEAR                         = 0x2601;
constexpr GLenum LX_GL_LINEAR_MIPMAP_LINEAR           = 0x2703;
constexpr GLenum LX_GL_REPEAT                         = 0x2901;
constexpr GLenum LX_GL_CLAMP_TO_EDGE                  = 0x812F;
constexpr GLenum LX_GL_CLAMP_TO_BORDER                = 0x812D;
constexpr GLenum LX_GL_TEXTURE_BORDER_COLOR           = 0x1004;
constexpr GLenum LX_GL_RGB                            = 0x1907;
constexpr GLenum LX_GL_RGBA                           = 0x1908;
constexpr GLenum LX_GL_RGBA8                          = 0x8058;
constexpr GLenum LX_GL_RGBA16F                        = 0x881A;
constexpr GLenum LX_GL_DEPTH_COMPONENT                = 0x1902;
constexpr GLenum LX_GL_DEPTH_COMPONENT24              = 0x81A6;
constexpr GLenum LX_GL_UNSIGNED_BYTE                  = 0x1401;
constexpr GLenum LX_GL_FLOAT                          = 0x1406;
constexpr GLenum LX_GL_UNPACK_ALIGNMENT               = 0x0CF5;
constexpr GLenum LX_GL_PACK_ALIGNMENT                 = 0x0D05;
constexpr GLenum LX_GL_VENDOR                         = 0x1F00;
constexpr GLenum LX_GL_RENDERER                       = 0x1F01;
constexpr GLenum LX_GL_VERSION                        = 0x1F02;
constexpr GLenum LX_GL_MULTISAMPLE                    = 0x809D;
constexpr GLenum LX_GL_TEXTURE_MAX_ANISOTROPY_EXT     = 0x84FE;
constexpr GLenum LX_GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT = 0x84FF;
constexpr GLenum LX_GL_ARRAY_BUFFER                   = 0x8892;
constexpr GLenum LX_GL_STATIC_DRAW                    = 0x88E4;
constexpr GLenum LX_GL_DYNAMIC_DRAW                   = 0x88E8;
constexpr GLenum LX_GL_FRAGMENT_SHADER                = 0x8B30;
constexpr GLenum LX_GL_VERTEX_SHADER                  = 0x8B31;
constexpr GLenum LX_GL_COMPILE_STATUS                 = 0x8B81;
constexpr GLenum LX_GL_LINK_STATUS                    = 0x8B82;
constexpr GLenum LX_GL_FRAMEBUFFER                    = 0x8D40;
constexpr GLenum LX_GL_READ_FRAMEBUFFER               = 0x8CA8;
constexpr GLenum LX_GL_DRAW_FRAMEBUFFER               = 0x8CA9;
constexpr GLenum LX_GL_RENDERBUFFER                   = 0x8D41;
constexpr GLenum LX_GL_COLOR_ATTACHMENT0              = 0x8CE0;
constexpr GLenum LX_GL_DEPTH_ATTACHMENT               = 0x8D00;
constexpr GLenum LX_GL_FRAMEBUFFER_COMPLETE           = 0x8CD5;
constexpr GLenum LX_GL_NONE                           = 0;
constexpr GLenum LX_GL_POLYGON_OFFSET_FILL            = 0x8037;
constexpr GLenum LX_GL_SCISSOR_TEST                   = 0x0C11;

// WGL ARB constants
constexpr int LX_WGL_DRAW_TO_WINDOW_ARB      = 0x2001;
constexpr int LX_WGL_SUPPORT_OPENGL_ARB      = 0x2010;
constexpr int LX_WGL_DOUBLE_BUFFER_ARB       = 0x2011;
constexpr int LX_WGL_PIXEL_TYPE_ARB          = 0x2013;
constexpr int LX_WGL_TYPE_RGBA_ARB           = 0x202B;
constexpr int LX_WGL_COLOR_BITS_ARB          = 0x2014;
constexpr int LX_WGL_DEPTH_BITS_ARB          = 0x2022;
constexpr int LX_WGL_STENCIL_BITS_ARB        = 0x2023;
constexpr int LX_WGL_SAMPLE_BUFFERS_ARB      = 0x2041;
constexpr int LX_WGL_SAMPLES_ARB             = 0x2042;
constexpr int LX_WGL_CONTEXT_MAJOR_ARB       = 0x2091;
constexpr int LX_WGL_CONTEXT_MINOR_ARB       = 0x2092;
constexpr int LX_WGL_CONTEXT_PROFILE_ARB     = 0x9126;
constexpr int LX_WGL_CONTEXT_CORE_BIT_ARB    = 0x00000001;

// Function pointer typedefs
using PFN_wglCreateContext       = HGLRC(APIENTRY*)(HDC);
using PFN_wglDeleteContext       = BOOL(APIENTRY*)(HGLRC);
using PFN_wglMakeCurrent         = BOOL(APIENTRY*)(HDC, HGLRC);
using PFN_wglGetProcAddress      = PROC(APIENTRY*)(LPCSTR);
using PFN_wglChoosePixelFormatARB = BOOL(APIENTRY*)(HDC, const int*, const FLOAT*, UINT, int*, UINT*);
using PFN_wglCreateContextAttribsARB = HGLRC(APIENTRY*)(HDC, HGLRC, const int*);
using PFN_wglSwapIntervalEXT     = BOOL(APIENTRY*)(int);

using PFN_glViewport             = void(APIENTRY*)(GLint, GLint, GLsizei, GLsizei);
using PFN_glClearColor           = void(APIENTRY*)(GLfloat, GLfloat, GLfloat, GLfloat);
using PFN_glClear                = void(APIENTRY*)(GLbitfield);
using PFN_glEnable               = void(APIENTRY*)(GLenum);
using PFN_glDisable              = void(APIENTRY*)(GLenum);
using PFN_glDepthFunc            = void(APIENTRY*)(GLenum);
using PFN_glDepthMask            = void(APIENTRY*)(GLboolean);
using PFN_glCullFace             = void(APIENTRY*)(GLenum);
using PFN_glFrontFace            = void(APIENTRY*)(GLenum);
using PFN_glPolygonMode          = void(APIENTRY*)(GLenum, GLenum);
using PFN_glPolygonOffset        = void(APIENTRY*)(GLfloat, GLfloat);
using PFN_glBlendFunc            = void(APIENTRY*)(GLenum, GLenum);
using PFN_glDrawArrays           = void(APIENTRY*)(GLenum, GLint, GLsizei);
using PFN_glDrawBuffer           = void(APIENTRY*)(GLenum);
using PFN_glReadBuffer           = void(APIENTRY*)(GLenum);
using PFN_glReadPixels           = void(APIENTRY*)(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, GLvoid*);
using PFN_glPixelStorei          = void(APIENTRY*)(GLenum, GLint);
using PFN_glGetString            = const GLubyte*(APIENTRY*)(GLenum);
using PFN_glGetFloatv            = void(APIENTRY*)(GLenum, GLfloat*);
using PFN_glGetIntegerv          = void(APIENTRY*)(GLenum, GLint*);
using PFN_glGenTextures          = void(APIENTRY*)(GLsizei, GLuint*);
using PFN_glDeleteTextures       = void(APIENTRY*)(GLsizei, const GLuint*);
using PFN_glBindTexture          = void(APIENTRY*)(GLenum, GLuint);
using PFN_glTexImage2D           = void(APIENTRY*)(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const GLvoid*);
using PFN_glTexSubImage2D        = void(APIENTRY*)(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, const GLvoid*);
using PFN_glTexParameteri        = void(APIENTRY*)(GLenum, GLenum, GLint);
using PFN_glTexParameterf        = void(APIENTRY*)(GLenum, GLenum, GLfloat);
using PFN_glTexParameterfv       = void(APIENTRY*)(GLenum, GLenum, const GLfloat*);
using PFN_glLineWidth            = void(APIENTRY*)(GLfloat);
using PFN_glColorMask            = void(APIENTRY*)(GLboolean, GLboolean, GLboolean, GLboolean);

// GL 1.3 - 3.3 extension functions
using PFN_glActiveTexture        = void(APIENTRY*)(GLenum);
using PFN_glGenBuffers           = void(APIENTRY*)(GLsizei, GLuint*);
using PFN_glDeleteBuffers        = void(APIENTRY*)(GLsizei, const GLuint*);
using PFN_glBindBuffer           = void(APIENTRY*)(GLenum, GLuint);
using PFN_glBufferData           = void(APIENTRY*)(GLenum, GLsizeiptr, const GLvoid*, GLenum);
using PFN_glBufferSubData        = void(APIENTRY*)(GLenum, GLintptr, GLsizeiptr, const GLvoid*);
using PFN_glGenVertexArrays      = void(APIENTRY*)(GLsizei, GLuint*);
using PFN_glDeleteVertexArrays   = void(APIENTRY*)(GLsizei, const GLuint*);
using PFN_glBindVertexArray      = void(APIENTRY*)(GLuint);
using PFN_glEnableVertexAttribArray = void(APIENTRY*)(GLuint);
using PFN_glVertexAttribPointer  = void(APIENTRY*)(GLuint, GLint, GLenum, GLboolean, GLsizei, const GLvoid*);
using PFN_glCreateShader         = GLuint(APIENTRY*)(GLenum);
using PFN_glDeleteShader         = void(APIENTRY*)(GLuint);
using PFN_glShaderSource         = void(APIENTRY*)(GLuint, GLsizei, const GLchar* const*, const GLint*);
using PFN_glCompileShader        = void(APIENTRY*)(GLuint);
using PFN_glGetShaderiv          = void(APIENTRY*)(GLuint, GLenum, GLint*);
using PFN_glGetShaderInfoLog     = void(APIENTRY*)(GLuint, GLsizei, GLsizei*, GLchar*);
using PFN_glCreateProgram        = GLuint(APIENTRY*)();
using PFN_glDeleteProgram        = void(APIENTRY*)(GLuint);
using PFN_glAttachShader         = void(APIENTRY*)(GLuint, GLuint);
using PFN_glLinkProgram          = void(APIENTRY*)(GLuint);
using PFN_glGetProgramiv         = void(APIENTRY*)(GLuint, GLenum, GLint*);
using PFN_glGetProgramInfoLog    = void(APIENTRY*)(GLuint, GLsizei, GLsizei*, GLchar*);
using PFN_glUseProgram           = void(APIENTRY*)(GLuint);
using PFN_glGetUniformLocation   = GLint(APIENTRY*)(GLuint, const GLchar*);
using PFN_glUniform1i            = void(APIENTRY*)(GLint, GLint);
using PFN_glUniform1f            = void(APIENTRY*)(GLint, GLfloat);
using PFN_glUniform2f            = void(APIENTRY*)(GLint, GLfloat, GLfloat);
using PFN_glUniform3f            = void(APIENTRY*)(GLint, GLfloat, GLfloat, GLfloat);
using PFN_glUniform4f            = void(APIENTRY*)(GLint, GLfloat, GLfloat, GLfloat, GLfloat);
using PFN_glUniform3fv           = void(APIENTRY*)(GLint, GLsizei, const GLfloat*);
using PFN_glUniform4fv           = void(APIENTRY*)(GLint, GLsizei, const GLfloat*);
using PFN_glUniformMatrix4fv     = void(APIENTRY*)(GLint, GLsizei, GLboolean, const GLfloat*);
using PFN_glUniformMatrix3fv     = void(APIENTRY*)(GLint, GLsizei, GLboolean, const GLfloat*);
using PFN_glGenFramebuffers      = void(APIENTRY*)(GLsizei, GLuint*);
using PFN_glDeleteFramebuffers   = void(APIENTRY*)(GLsizei, const GLuint*);
using PFN_glBindFramebuffer      = void(APIENTRY*)(GLenum, GLuint);
using PFN_glFramebufferTexture2D = void(APIENTRY*)(GLenum, GLenum, GLenum, GLuint, GLint);
using PFN_glFramebufferRenderbuffer = void(APIENTRY*)(GLenum, GLenum, GLenum, GLuint);
using PFN_glCheckFramebufferStatus = GLenum(APIENTRY*)(GLenum);
using PFN_glGenRenderbuffers     = void(APIENTRY*)(GLsizei, GLuint*);
using PFN_glDeleteRenderbuffers  = void(APIENTRY*)(GLsizei, const GLuint*);
using PFN_glBindRenderbuffer     = void(APIENTRY*)(GLenum, GLuint);
using PFN_glRenderbufferStorage  = void(APIENTRY*)(GLenum, GLenum, GLsizei, GLsizei);
using PFN_glRenderbufferStorageMultisample = void(APIENTRY*)(GLenum, GLsizei, GLenum, GLsizei, GLsizei);
using PFN_glBlitFramebuffer      = void(APIENTRY*)(GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLint, GLbitfield, GLenum);
using PFN_glGenerateMipmap       = void(APIENTRY*)(GLenum);

namespace lityx_gl {
namespace {

struct GlFuncs {
  HMODULE dll = nullptr;
  PFN_wglCreateContext wglCreateContext = nullptr;
  PFN_wglDeleteContext wglDeleteContext = nullptr;
  PFN_wglMakeCurrent wglMakeCurrent = nullptr;
  PFN_wglGetProcAddress wglGetProcAddress = nullptr;
  PFN_wglSwapIntervalEXT wglSwapIntervalEXT = nullptr;

  PFN_glViewport glViewport = nullptr;
  PFN_glClearColor glClearColor = nullptr;
  PFN_glClear glClear = nullptr;
  PFN_glEnable glEnable = nullptr;
  PFN_glDisable glDisable = nullptr;
  PFN_glDepthFunc glDepthFunc = nullptr;
  PFN_glDepthMask glDepthMask = nullptr;
  PFN_glCullFace glCullFace = nullptr;
  PFN_glFrontFace glFrontFace = nullptr;
  PFN_glPolygonMode glPolygonMode = nullptr;
  PFN_glPolygonOffset glPolygonOffset = nullptr;
  PFN_glBlendFunc glBlendFunc = nullptr;
  PFN_glDrawArrays glDrawArrays = nullptr;
  PFN_glDrawBuffer glDrawBuffer = nullptr;
  PFN_glReadBuffer glReadBuffer = nullptr;
  PFN_glReadPixels glReadPixels = nullptr;
  PFN_glPixelStorei glPixelStorei = nullptr;
  PFN_glGetString glGetString = nullptr;
  PFN_glGetFloatv glGetFloatv = nullptr;
  PFN_glGetIntegerv glGetIntegerv = nullptr;
  PFN_glGenTextures glGenTextures = nullptr;
  PFN_glDeleteTextures glDeleteTextures = nullptr;
  PFN_glBindTexture glBindTexture = nullptr;
  PFN_glTexImage2D glTexImage2D = nullptr;
  PFN_glTexSubImage2D glTexSubImage2D = nullptr;
  PFN_glTexParameteri glTexParameteri = nullptr;
  PFN_glTexParameterf glTexParameterf = nullptr;
  PFN_glTexParameterfv glTexParameterfv = nullptr;
  PFN_glLineWidth glLineWidth = nullptr;
  PFN_glColorMask glColorMask = nullptr;

  PFN_glActiveTexture glActiveTexture = nullptr;
  PFN_glGenBuffers glGenBuffers = nullptr;
  PFN_glDeleteBuffers glDeleteBuffers = nullptr;
  PFN_glBindBuffer glBindBuffer = nullptr;
  PFN_glBufferData glBufferData = nullptr;
  PFN_glBufferSubData glBufferSubData = nullptr;
  PFN_glGenVertexArrays glGenVertexArrays = nullptr;
  PFN_glDeleteVertexArrays glDeleteVertexArrays = nullptr;
  PFN_glBindVertexArray glBindVertexArray = nullptr;
  PFN_glEnableVertexAttribArray glEnableVertexAttribArray = nullptr;
  PFN_glVertexAttribPointer glVertexAttribPointer = nullptr;
  PFN_glCreateShader glCreateShader = nullptr;
  PFN_glDeleteShader glDeleteShader = nullptr;
  PFN_glShaderSource glShaderSource = nullptr;
  PFN_glCompileShader glCompileShader = nullptr;
  PFN_glGetShaderiv glGetShaderiv = nullptr;
  PFN_glGetShaderInfoLog glGetShaderInfoLog = nullptr;
  PFN_glCreateProgram glCreateProgram = nullptr;
  PFN_glDeleteProgram glDeleteProgram = nullptr;
  PFN_glAttachShader glAttachShader = nullptr;
  PFN_glLinkProgram glLinkProgram = nullptr;
  PFN_glGetProgramiv glGetProgramiv = nullptr;
  PFN_glGetProgramInfoLog glGetProgramInfoLog = nullptr;
  PFN_glUseProgram glUseProgram = nullptr;
  PFN_glGetUniformLocation glGetUniformLocation = nullptr;
  PFN_glUniform1i glUniform1i = nullptr;
  PFN_glUniform1f glUniform1f = nullptr;
  PFN_glUniform2f glUniform2f = nullptr;
  PFN_glUniform3f glUniform3f = nullptr;
  PFN_glUniform4f glUniform4f = nullptr;
  PFN_glUniform3fv glUniform3fv = nullptr;
  PFN_glUniform4fv glUniform4fv = nullptr;
  PFN_glUniformMatrix4fv glUniformMatrix4fv = nullptr;
  PFN_glUniformMatrix3fv glUniformMatrix3fv = nullptr;
  PFN_glGenFramebuffers glGenFramebuffers = nullptr;
  PFN_glDeleteFramebuffers glDeleteFramebuffers = nullptr;
  PFN_glBindFramebuffer glBindFramebuffer = nullptr;
  PFN_glFramebufferTexture2D glFramebufferTexture2D = nullptr;
  PFN_glFramebufferRenderbuffer glFramebufferRenderbuffer = nullptr;
  PFN_glCheckFramebufferStatus glCheckFramebufferStatus = nullptr;
  PFN_glGenRenderbuffers glGenRenderbuffers = nullptr;
  PFN_glDeleteRenderbuffers glDeleteRenderbuffers = nullptr;
  PFN_glBindRenderbuffer glBindRenderbuffer = nullptr;
  PFN_glRenderbufferStorage glRenderbufferStorage = nullptr;
  PFN_glRenderbufferStorageMultisample glRenderbufferStorageMultisample = nullptr;
  PFN_glBlitFramebuffer glBlitFramebuffer = nullptr;
  PFN_glGenerateMipmap glGenerateMipmap = nullptr;
};

struct GpuTexEntry {
  GLuint gl_id = 0;
  int width = 0;
  int height = 0;
  uint64_t version = 0;
};

struct GpuMeshEntry {
  GLuint vao = 0;
  GLuint vbo = 0;
  GLsizei vert_count = 0;
  uint64_t version = 0;
};

struct Mat4 {
  float m[16]{}; // column-major
  static Mat4 identity() {
    Mat4 r{};
    r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
    return r;
  }
  static Mat4 mul(const Mat4& a, const Mat4& b) {
    Mat4 r{};
    for (int col = 0; col < 4; ++col) {
      for (int row = 0; row < 4; ++row) {
        r.m[col * 4 + row] =
            a.m[0 * 4 + row] * b.m[col * 4 + 0] +
            a.m[1 * 4 + row] * b.m[col * 4 + 1] +
            a.m[2 * 4 + row] * b.m[col * 4 + 2] +
            a.m[3 * 4 + row] * b.m[col * 4 + 3];
      }
    }
    return r;
  }
};

struct Mat3 {
  float m[9]{}; // column-major
  static Mat3 from_mat4_normal(const Mat4& a) {
    // Cofactor transpose / inverse-transpose of upper-left 3x3
    float a00 = a.m[0], a01 = a.m[4], a02 = a.m[8];
    float a10 = a.m[1], a11 = a.m[5], a12 = a.m[9];
    float a20 = a.m[2], a21 = a.m[6], a22 = a.m[10];
    float c00 =  (a11 * a22 - a12 * a21);
    float c01 = -(a10 * a22 - a12 * a20);
    float c02 =  (a10 * a21 - a11 * a20);
    float c10 = -(a01 * a22 - a02 * a21);
    float c11 =  (a00 * a22 - a02 * a20);
    float c12 = -(a00 * a21 - a01 * a20);
    float c20 =  (a01 * a12 - a02 * a11);
    float c21 = -(a00 * a12 - a02 * a10);
    float c22 =  (a00 * a11 - a01 * a10);
    float det = a00 * c00 + a01 * c01 + a02 * c02;
    Mat3 r{};
    if (std::fabs(det) > 1e-8f) {
      float inv = 1.0f / det;
      r.m[0] = c00 * inv; r.m[3] = c01 * inv; r.m[6] = c02 * inv;
      r.m[1] = c10 * inv; r.m[4] = c11 * inv; r.m[7] = c12 * inv;
      r.m[2] = c20 * inv; r.m[5] = c21 * inv; r.m[8] = c22 * inv;
    } else {
      r.m[0] = r.m[4] = r.m[8] = 1.0f;
    }
    return r;
  }
};

constexpr double LX_PI_D = 3.14159265358979323846;
constexpr double LX_D2R = LX_PI_D / 180.0;

struct V3d { double x, y, z; };
inline V3d v3_cross(V3d a, V3d b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double v3_dot(V3d a, V3d b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3d v3_norm(V3d v) {
  double n = std::sqrt(v3_dot(v, v));
  return n > 1e-12 ? V3d{v.x / n, v.y / n, v.z / n} : V3d{0.0, 1.0, 0.0};
}

Mat4 build_model_matrix(float tx, float ty, float tz,
                        float rx_deg, float ry_deg, float rz_deg,
                        float sx, float sy, float sz) {
  float rx = rx_deg * static_cast<float>(LX_D2R);
  float ry = ry_deg * static_cast<float>(LX_D2R);
  float rz = rz_deg * static_cast<float>(LX_D2R);
  float cx = std::cos(rx), qx = std::sin(rx);
  float cy = std::cos(ry), qy = std::sin(ry);
  float cz = std::cos(rz), qz = std::sin(rz);

  Mat4 S = Mat4::identity();
  S.m[0] = sx; S.m[5] = sy; S.m[10] = sz;

  Mat4 Rx = Mat4::identity();
  Rx.m[5] = cx;  Rx.m[9] = -qx;
  Rx.m[6] = qx;  Rx.m[10] = cx;

  Mat4 Ry = Mat4::identity();
  Ry.m[0] = cy;  Ry.m[8] = qy;
  Ry.m[2] = -qy; Ry.m[10] = cy;

  Mat4 Rz = Mat4::identity();
  Rz.m[0] = cz;  Rz.m[4] = -qz;
  Rz.m[1] = qz;  Rz.m[5] = cz;

  Mat4 T = Mat4::identity();
  T.m[12] = tx; T.m[13] = ty; T.m[14] = tz;

  return Mat4::mul(T, Mat4::mul(Rz, Mat4::mul(Ry, Mat4::mul(Rx, S))));
}

// Exact match to lx_world_to_camera() in lityx_stdlib.cpp (with OpenGL -Z forward)
Mat4 build_view_matrix(const GpuFrameParams& p) {
  double yaw = p.cam_yaw * LX_D2R;
  double pitch = p.cam_pitch * LX_D2R;
  double roll = p.cam_roll * LX_D2R;
  double cy = std::cos(yaw), sy = std::sin(yaw);
  double cp = std::cos(pitch), sp = std::sin(pitch);
  double cr = std::cos(roll), sr = std::sin(roll);

  // Basis rows for (dx, dy, dz) -> (gl_x, gl_y, gl_z)
  double vx_x = cy, vx_y = 0.0, vx_z = sy;
  double vz_x = -sy, vz_z = cy;

  double vy_x = sp * vz_x, vy_y = cp, vy_z = sp * vz_z;
  double vz2_x = cp * vz_x, vz2_y = -sp, vz2_z = cp * vz_z;

  double rx_x = cr * vx_x + sr * vy_x;
  double rx_y = cr * vx_y + sr * vy_y;
  double rx_z = cr * vx_z + sr * vy_z;

  double ry_x = -sr * vx_x + cr * vy_x;
  double ry_y = -sr * vx_y + cr * vy_y;
  double ry_z = -sr * vx_z + cr * vy_z;

  Mat4 V = Mat4::identity();
  V.m[0] = static_cast<float>(rx_x);  V.m[4] = static_cast<float>(rx_y);  V.m[8]  = static_cast<float>(rx_z);
  V.m[1] = static_cast<float>(ry_x);  V.m[5] = static_cast<float>(ry_y);  V.m[9]  = static_cast<float>(ry_z);
  V.m[2] = static_cast<float>(vz2_x); V.m[6] = static_cast<float>(vz2_y); V.m[10] = static_cast<float>(vz2_z);

  V.m[12] = static_cast<float>(-(rx_x * p.cam_x + rx_y * p.cam_y + rx_z * p.cam_z));
  V.m[13] = static_cast<float>(-(ry_x * p.cam_x + ry_y * p.cam_y + ry_z * p.cam_z));
  V.m[14] = static_cast<float>(-(vz2_x * p.cam_x + vz2_y * p.cam_y + vz2_z * p.cam_z));
  return V;
}

Mat4 build_proj_matrix(const GpuFrameParams& p) {
  double fov = std::clamp(p.cam_fov, 20.0, 130.0);
  double aspect = p.height > 0 ? static_cast<double>(p.width) / static_cast<double>(p.height) : 1.0;
  double n = std::max(0.02, p.near_clip);
  double f = std::max(n + 1.0, p.far_clip);
  double t = 1.0 / std::tan(fov * 0.5 * LX_D2R);

  Mat4 P{};
  P.m[0] = static_cast<float>(t / aspect);
  P.m[5] = static_cast<float>(t);
  P.m[10] = static_cast<float>(-(f + n) / (f - n));
  P.m[11] = -1.0f;
  P.m[14] = static_cast<float>(-(2.0 * f * n) / (f - n));
  return P;
}

Mat4 build_shadow_vp(const GpuFrameParams& p) {
  V3d ldir = v3_norm({p.light_dx, p.light_dy, p.light_dz});
  V3d right = std::fabs(ldir.y) < 0.99
                  ? v3_norm(v3_cross({0.0, 1.0, 0.0}, ldir))
                  : v3_norm(v3_cross({0.0, 0.0, 1.0}, ldir));
  V3d up = v3_norm(v3_cross(ldir, right));

  double yaw = p.cam_yaw * LX_D2R;
  double pitch = p.cam_pitch * LX_D2R;
  V3d cam_fwd = {std::sin(yaw) * std::cos(pitch), std::sin(pitch), -std::cos(yaw) * std::cos(pitch)};
  V3d center = {p.cam_x + cam_fwd.x * 14.0, p.cam_y * 0.25, p.cam_z + cam_fwd.z * 14.0};

  // Snap shadow center to texel grid to prevent shimmering when camera moves
  const double half_ext = 28.0;
  const int res = std::clamp(p.shadow_res, 128, 2048);
  const double texel = (half_ext * 2.0) / static_cast<double>(res);
  double cr = std::floor(v3_dot(center, right) / texel) * texel;
  double cu = std::floor(v3_dot(center, up) / texel) * texel;
  double cd = v3_dot(center, ldir);
  center = {
      right.x * cr + up.x * cu + ldir.x * cd,
      right.y * cr + up.y * cu + ldir.y * cd,
      right.z * cr + up.z * cu + ldir.z * cd
  };

  const double d_min = -48.0, d_max = 48.0;
  const double inv_h = 1.0 / half_ext;
  const double inv_d = 2.0 / (d_max - d_min);

  // Maps world point directly to light clip NDC [-1, 1]^3 where closest to light = -1 (depth 0)
  Mat4 L{};
  L.m[0]  = static_cast<float>(right.x * inv_h);
  L.m[4]  = static_cast<float>(right.y * inv_h);
  L.m[8]  = static_cast<float>(right.z * inv_h);
  L.m[12] = static_cast<float>(-v3_dot(center, right) * inv_h);

  L.m[1]  = static_cast<float>(up.x * inv_h);
  L.m[5]  = static_cast<float>(up.y * inv_h);
  L.m[9]  = static_cast<float>(up.z * inv_h);
  L.m[13] = static_cast<float>(-v3_dot(center, up) * inv_h);

  // Closer to light => larger dot(rel, ldir) => smaller NDC z
  L.m[2]  = static_cast<float>(-ldir.x * inv_d);
  L.m[6]  = static_cast<float>(-ldir.y * inv_d);
  L.m[10] = static_cast<float>(-ldir.z * inv_d);
  L.m[14] = static_cast<float>((d_max + v3_dot(center, ldir)) * inv_d - 1.0);
  L.m[15] = 1.0f;
  return L;
}

// ---------- GLSL 330 Core Shaders ----------
static const char* kFullQuadVS = R"GLSL(#version 330 core
out vec2 v_uv;
void main() {
  vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0,
                  (gl_VertexID == 2) ? 3.0 : -1.0);
  v_uv = pos * 0.5 + 0.5;
  gl_Position = vec4(pos, 0.0, 1.0);
}
)GLSL";

static const char* kSkyFS = R"GLSL(#version 330 core
in vec2 v_uv;
out vec4 frag_color;
uniform vec2 u_res;
uniform float u_fov_deg;
uniform float u_pitch_deg;
uniform vec3 u_sky_top;
uniform vec3 u_sky_bot;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_col;
uniform float u_sun_intensity;
uniform vec2 u_sun_uv;
uniform float u_sun_visible;
uniform float u_has_sky;
uniform vec3 u_clear_col;

vec3 srgb_to_lin(vec3 c) { return c * c; }

void main() {
  if (u_has_sky < 0.5) {
    frag_color = vec4(srgb_to_lin(u_clear_col), 1.0);
    return;
  }
  float fov_rad = clamp(u_fov_deg, 20.0, 130.0) * 0.0174532925;
  float focal = (u_res.y * 0.5) / tan(fov_rad * 0.5);
  float horizon = clamp(u_res.y * 0.5 + focal * tan(u_pitch_deg * 0.0174532925), 0.0, u_res.y);
  float sy = (1.0 - v_uv.y) * u_res.y;

  float t = (sy < horizon) ? (horizon > 0.0 ? sy / horizon : 1.0) : 1.0;
  vec3 col = mix(u_sky_top, u_sky_bot, pow(clamp(t, 0.0, 1.0), 0.85));

  if (sy >= horizon) {
    float gt = (u_res.y - horizon > 1.0) ? (sy - horizon) / (u_res.y - horizon) : 0.0;
    float fade = pow(clamp(gt, 0.0, 1.0), 0.7);
    col *= vec3(1.0 - 0.58 * fade, 1.0 - 0.56 * fade, 1.0 - 0.48 * fade);
  } else if (horizon - sy < u_res.y / 14.0) {
    float haze = 1.0 - (horizon - sy) / max(1.0, u_res.y / 14.0);
    haze = haze * haze * 0.25;
    col = mix(col, min(u_sky_bot + vec3(0.125, 0.102, 0.149), vec3(1.0)), haze);
  }

  vec3 hdr = srgb_to_lin(clamp(col, 0.0, 1.0));
  if (u_sun_visible > 0.5 && u_sun_intensity > 0.05) {
    float aspect = u_res.x / max(1.0, u_res.y);
    vec2 d = (v_uv - u_sun_uv) * vec2(aspect, 1.0);
    float rad = 0.16;
    float d2 = dot(d, d) / (rad * rad);
    if (d2 < 1.0) {
      float halo = pow(1.0 - d2, 4.0) * 0.85;
      float core = (d2 < 0.022) ? (1.0 - d2 / 0.022) * 2.4 : 0.0;
      hdr += u_sun_col * (halo + core);
    }
  }
  frag_color = vec4(hdr, 1.0);
}
)GLSL";

static const char* kShadowVS = R"GLSL(#version 330 core
layout(location = 0) in vec3 a_pos;
uniform mat4 u_light_vp;
uniform mat4 u_model;
void main() {
  gl_Position = u_light_vp * u_model * vec4(a_pos, 1.0);
}
)GLSL";

static const char* kShadowFS = R"GLSL(#version 330 core
void main() {}
)GLSL";

static const char* kSceneVS = R"GLSL(#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec3 a_color;

uniform mat4 u_view_proj;
uniform mat4 u_model;
uniform mat3 u_normal_mat;
uniform mat4 u_light_vp;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;
out vec3 v_color;
out vec4 v_shadow_coord;

void main() {
  vec4 wp = u_model * vec4(a_pos, 1.0);
  v_world_pos = wp.xyz;
  vec3 wn = u_normal_mat * a_normal;
  v_normal = (dot(wn, wn) > 1e-12) ? normalize(wn) : vec3(0.0, 1.0, 0.0);
  v_uv = a_uv;
  v_color = a_color;
  v_shadow_coord = u_light_vp * wp;
  gl_Position = u_view_proj * wp;
}
)GLSL";

static const char* kSceneFS = R"GLSL(#version 330 core
in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in vec3 v_color;
in vec4 v_shadow_coord;

out vec4 frag_color;

uniform sampler2D u_tex;
uniform sampler2D u_shadow_map;
uniform int u_has_tex;
uniform float u_roughness;
uniform float u_metallic;
uniform float u_emissive;
uniform int u_unlit;
uniform int u_double_sided;

uniform vec3 u_cam_pos;
uniform float u_ambient_int;
uniform vec3 u_ambient_col;
uniform vec3 u_light_dir;
uniform vec3 u_light_col;
uniform float u_light_int;

uniform int u_shadows_on;
uniform float u_shadow_texel;

uniform int u_point_count;
uniform vec4 u_point_pos_rad[16];
uniform vec4 u_point_col_int[16];

uniform int u_fog_on;
uniform float u_fog_start;
uniform float u_fog_end;
uniform vec3 u_fog_col;

vec3 srgb_to_lin(vec3 c) { return clamp(c, 0.0, 1.0) * clamp(c, 0.0, 1.0); }

float sample_shadow_pcf(vec3 n, vec3 ldir) {
  if (u_shadows_on == 0) return 1.0;
  vec3 sc = v_shadow_coord.xyz * 0.5 + 0.5;
  if (sc.x < 0.002 || sc.x > 0.998 || sc.y < 0.002 || sc.y > 0.998 || sc.z < 0.001 || sc.z > 0.999) {
    return 1.0;
  }
  float ndl = max(dot(n, ldir), 0.0);
  float bias = max(0.0024 * (1.0 - ndl), 0.0008);
  float lit = 0.0;
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      float d = texture(u_shadow_map, sc.xy + vec2(dx, dy) * u_shadow_texel).r;
      lit += (sc.z - bias <= d) ? 1.0 : 0.0;
    }
  }
  return lit / 9.0;
}

void main() {
  vec3 tex_srgb = texture(u_tex, v_uv).rgb;
  vec3 tex_lin = (u_has_tex != 0) ? srgb_to_lin(tex_srgb) : mix(vec3(0.92), srgb_to_lin(tex_srgb), 0.35);
  vec3 albedo = srgb_to_lin(v_color) * tex_lin;

  vec3 hdr;
  if (u_unlit != 0) {
    hdr = albedo * (1.0 + u_emissive);
  } else {
    vec3 n = (dot(v_normal, v_normal) > 1e-12) ? normalize(v_normal) : vec3(0.0, 1.0, 0.0);
    if (u_double_sided != 0 && !gl_FrontFacing) n = -n;

    vec3 dv = u_cam_pos - v_world_pos;
    vec3 vdir = (dot(dv, dv) > 1e-12) ? normalize(dv) : vec3(0.0, 0.0, 1.0);
    vec3 ldir = (dot(u_light_dir, u_light_dir) > 1e-12) ? normalize(u_light_dir) : vec3(0.0, 1.0, 0.0);

    float hemi = 0.55 + 0.45 * clamp(n.y, -1.0, 1.0);
    vec3 diff_acc = u_ambient_col * (u_ambient_int * hemi);
    vec3 spec_acc = vec3(0.0);

    float sh = sample_shadow_pcf(n, ldir);
    float ndl = max(dot(n, ldir), 0.0);
    float shininess = mix(96.0, 8.0, clamp(u_roughness, 0.05, 1.0));
    float spec_str = mix(0.18, 0.92, clamp(u_metallic, 0.0, 1.0)) * (1.0 - 0.65 * clamp(u_roughness, 0.0, 1.0));

    diff_acc += u_light_col * (u_light_int * ndl * sh);
    if (ndl > 0.0 && sh > 0.01) {
      vec3 hv = ldir + vdir;
      vec3 h = (dot(hv, hv) > 1e-12) ? normalize(hv) : n;
      float ndh = max(dot(n, h), 0.0);
      if (ndh > 0.0) {
        float sp = pow(ndh, shininess) * spec_str * u_light_int * sh;
        spec_acc += u_light_col * sp;
      }
    }

    for (int i = 0; i < u_point_count; ++i) {
      vec3 to_l = u_point_pos_rad[i].xyz - v_world_pos;
      float rad = u_point_pos_rad[i].w;
      if (rad <= 0.001) continue;
      float d2 = dot(to_l, to_l);
      if (d2 >= rad * rad) continue;
      float dist = sqrt(max(d2, 1e-6));
      vec3 pl = to_l / dist;
      float att = pow(max(1.0 - dist / rad, 0.0), 2.0) * u_point_col_int[i].w;
      float pndl = max(dot(n, pl), 0.0);
      vec3 pcol = srgb_to_lin(u_point_col_int[i].rgb);
      diff_acc += pcol * (pndl * att);
      if (pndl > 0.0) {
        vec3 phv = pl + vdir;
        vec3 h = (dot(phv, phv) > 1e-12) ? normalize(phv) : n;
        float pndh = max(dot(n, h), 0.0);
        if (pndh > 0.0) {
          float psp = pow(pndh, shininess) * spec_str * att;
          spec_acc += pcol * psp;
        }
      }
    }

    // Subtle grazing Fresnel rim light
    float rim = pow(1.0 - max(dot(n, vdir), 0.0), 3.0) * 0.14 * (1.0 - 0.5 * u_roughness);
    vec3 rim_col = u_ambient_col * rim;

    vec3 diff_albedo = albedo * (1.0 - 0.45 * u_metallic);
    vec3 spec_tint = mix(vec3(1.0), albedo, u_metallic);
    hdr = diff_albedo * diff_acc + spec_tint * spec_acc + rim_col + albedo * u_emissive;
  }

  if (u_fog_on != 0 && u_fog_end > u_fog_start + 0.001) {
    float dist = length(v_world_pos - u_cam_pos);
    float f = clamp((dist - u_fog_start) / (u_fog_end - u_fog_start), 0.0, 1.0);
    hdr = mix(hdr, srgb_to_lin(u_fog_col), f);
  }

  frag_color = vec4(hdr, 1.0);
}
)GLSL";

static const char* kLineVS = R"GLSL(#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_color;
uniform mat4 u_view_proj;
out vec3 v_world_pos;
out vec3 v_color;
void main() {
  v_world_pos = a_pos;
  v_color = a_color;
  gl_Position = u_view_proj * vec4(a_pos, 1.0);
}
)GLSL";

static const char* kLineFS = R"GLSL(#version 330 core
in vec3 v_world_pos;
in vec3 v_color;
out vec4 frag_color;
uniform vec3 u_cam_pos;
uniform int u_fog_on;
uniform float u_fog_start;
uniform float u_fog_end;
uniform vec3 u_fog_col;
vec3 srgb_to_lin(vec3 c) { return clamp(c, 0.0, 1.0) * clamp(c, 0.0, 1.0); }
void main() {
  vec3 hdr = srgb_to_lin(v_color) * 1.15;
  if (u_fog_on != 0 && u_fog_end > u_fog_start + 0.001) {
    float dist = length(v_world_pos - u_cam_pos);
    float f = clamp((dist - u_fog_start) / (u_fog_end - u_fog_start), 0.0, 1.0);
    hdr = mix(hdr, srgb_to_lin(u_fog_col), f);
  }
  frag_color = vec4(hdr, 1.0);
}
)GLSL";

static const char* kBloomExtractFS = R"GLSL(#version 330 core
in vec2 v_uv;
out vec4 frag_color;
uniform sampler2D u_scene;
uniform float u_threshold;
void main() {
  vec3 c = texture(u_scene, v_uv).rgb;
  float lum = max(c.r, max(c.g, c.b));
  float soft = clamp((lum - u_threshold + 0.25) / 0.5, 0.0, 1.0);
  float contrib = max(lum - u_threshold, 0.0) + soft * soft * 0.25;
  vec3 out_c = (lum > 1e-4) ? c * (contrib / lum) : vec3(0.0);
  frag_color = vec4(out_c, 1.0);
}
)GLSL";

static const char* kBloomBlurFS = R"GLSL(#version 330 core
in vec2 v_uv;
out vec4 frag_color;
uniform sampler2D u_src;
uniform vec2 u_dir;
void main() {
  // 9-tap separable Gaussian
  float w[5] = float[](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
  vec3 sum = texture(u_src, v_uv).rgb * w[0];
  for (int i = 1; i < 5; ++i) {
    sum += texture(u_src, v_uv + u_dir * float(i)).rgb * w[i];
    sum += texture(u_src, v_uv - u_dir * float(i)).rgb * w[i];
  }
  frag_color = vec4(sum, 1.0);
}
)GLSL";

static const char* kCompositeFS = R"GLSL(#version 330 core
in vec2 v_uv;
out vec4 frag_color;
uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform int u_bloom_on;
uniform float u_bloom_int;
uniform int u_tonemap_on;

vec3 aces_tonemap(vec3 x) {
  x = max(x, vec3(0.0));
  const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
  vec3 hdr = texture(u_scene, v_uv).rgb;
  if (u_bloom_on != 0) {
    hdr += texture(u_bloom, v_uv).rgb * u_bloom_int;
  }
  if (u_tonemap_on != 0) {
    vec2 p = v_uv * 2.0 - 1.0;
    float vig = 1.0 - 0.13 * clamp(dot(p, p), 0.0, 1.5);
    hdr = aces_tonemap(hdr * 1.12) * vig;
  }
  vec3 srgb = sqrt(clamp(hdr, 0.0, 1.0));
  frag_color = vec4(srgb, 1.0);
}
)GLSL";

static const char* kHudFS = R"GLSL(#version 330 core
in vec2 v_uv;
out vec4 frag_color;
uniform sampler2D u_hud;
void main() {
  // Row 0 of CPU hud_rgba is top of screen
  vec4 c = texture(u_hud, vec2(v_uv.x, 1.0 - v_uv.y));
  if (c.a < 0.004) discard;
  frag_color = c;
}
)GLSL";

struct GlState {
  bool active = false;
  HWND hwnd = nullptr;
  HDC hdc = nullptr;
  HGLRC hglrc = nullptr;
  GlFuncs gl;
  int samples = 0;
  int last_swap_interval = -1;
  float max_anisotropy = 1.0f;
  std::string info;

  // Empty VAO for fullscreen triangle draws
  GLuint quad_vao = 0;
  // Built-in default micro-detail texture bound to slot 0
  GLuint default_tex = 0;

  // Dynamic streaming VBOs
  GLuint dyn_vao = 0;
  GLuint dyn_vbo = 0;
  size_t dyn_vbo_cap = 0;
  GLuint line_vao = 0;
  GLuint line_vbo = 0;
  size_t line_vbo_cap = 0;

  // Shaders
  GLuint prog_sky = 0;
  GLuint prog_shadow = 0;
  GLuint prog_scene = 0;
  GLuint prog_line = 0;
  GLuint prog_bloom_ext = 0;
  GLuint prog_bloom_blur = 0;
  GLuint prog_comp = 0;
  GLuint prog_hud = 0;

  // Cached scene uniforms
  GLint u_sc_vp = -1, u_sc_model = -1, u_sc_nmat = -1, u_sc_lvp = -1;
  GLint u_sc_tex = -1, u_sc_smap = -1, u_sc_has_tex = -1;
  GLint u_sc_rough = -1, u_sc_metal = -1, u_sc_emiss = -1, u_sc_unlit = -1, u_sc_dsided = -1;
  GLint u_sc_cam = -1, u_sc_amb_i = -1, u_sc_amb_c = -1;
  GLint u_sc_ldir = -1, u_sc_lcol = -1, u_sc_lint = -1;
  GLint u_sc_sh_on = -1, u_sc_sh_tx = -1;
  GLint u_sc_pt_cnt = -1, u_sc_pt_pr = -1, u_sc_pt_ci = -1;
  GLint u_sc_fog_on = -1, u_sc_fog_s = -1, u_sc_fog_e = -1, u_sc_fog_c = -1;

  // Framebuffers
  int fb_w = 0, fb_h = 0, fb_samples = -1;
  GLuint msaa_fbo = 0, msaa_color_rb = 0, msaa_depth_rb = 0;
  GLuint resolve_fbo = 0, resolve_tex = 0, resolve_depth_rb = 0;
  GLuint bloom_fbo[2]{0, 0}, bloom_tex[2]{0, 0};
  int bloom_w = 0, bloom_h = 0;

  GLuint shadow_fbo = 0, shadow_tex = 0;
  int shadow_res = 0;

  // 2D HUD overlay texture
  GLuint hud_tex = 0;
  int hud_w = 0, hud_h = 0;

  // VRAM caches
  std::unordered_map<int64_t, GpuTexEntry> textures;
  std::unordered_map<int64_t, GpuMeshEntry> meshes;

  // Scratch vectors reused across frames to avoid heap churn
  std::vector<GpuVertex> batch_verts;
  std::vector<float> line_verts;
  struct BatchRange {
    size_t start;
    size_t count;
    GpuMaterial mat;
  };
  std::vector<BatchRange> batch_ranges;
};

GlState& S() {
  static GlState s;
  return s;
}

void* gl_proc(const GlFuncs& gl, const char* name) {
  if (gl.wglGetProcAddress) {
    PROC p = gl.wglGetProcAddress(name);
    if (p && p != reinterpret_cast<PROC>(1) && p != reinterpret_cast<PROC>(2) &&
        p != reinterpret_cast<PROC>(3) && p != reinterpret_cast<PROC>(-1)) {
      return reinterpret_cast<void*>(p);
    }
  }
  return gl.dll ? reinterpret_cast<void*>(GetProcAddress(gl.dll, name)) : nullptr;
}

bool load_gl_core(GlFuncs& gl) {
  if (!gl.dll) gl.dll = LoadLibraryA("opengl32.dll");
  if (!gl.dll) return false;
#define LOAD_WGL(fn) gl.fn = reinterpret_cast<PFN_##fn>(GetProcAddress(gl.dll, #fn)); if (!gl.fn) return false
  LOAD_WGL(wglCreateContext);
  LOAD_WGL(wglDeleteContext);
  LOAD_WGL(wglMakeCurrent);
  LOAD_WGL(wglGetProcAddress);
#undef LOAD_WGL
  gl.wglSwapIntervalEXT = reinterpret_cast<PFN_wglSwapIntervalEXT>(gl_proc(gl, "wglSwapIntervalEXT"));

#define LOAD_GL(fn) gl.fn = reinterpret_cast<PFN_##fn>(gl_proc(gl, #fn)); if (!gl.fn) return false
  LOAD_GL(glViewport);
  LOAD_GL(glClearColor);
  LOAD_GL(glClear);
  LOAD_GL(glEnable);
  LOAD_GL(glDisable);
  LOAD_GL(glDepthFunc);
  LOAD_GL(glDepthMask);
  LOAD_GL(glCullFace);
  LOAD_GL(glFrontFace);
  LOAD_GL(glPolygonMode);
  LOAD_GL(glPolygonOffset);
  LOAD_GL(glBlendFunc);
  LOAD_GL(glDrawArrays);
  LOAD_GL(glDrawBuffer);
  LOAD_GL(glReadBuffer);
  LOAD_GL(glReadPixels);
  LOAD_GL(glPixelStorei);
  LOAD_GL(glGetString);
  LOAD_GL(glGetFloatv);
  LOAD_GL(glGetIntegerv);
  LOAD_GL(glGenTextures);
  LOAD_GL(glDeleteTextures);
  LOAD_GL(glBindTexture);
  LOAD_GL(glTexImage2D);
  LOAD_GL(glTexSubImage2D);
  LOAD_GL(glTexParameteri);
  LOAD_GL(glTexParameterf);
  LOAD_GL(glTexParameterfv);
  LOAD_GL(glLineWidth);
  LOAD_GL(glColorMask);

  LOAD_GL(glActiveTexture);
  LOAD_GL(glGenBuffers);
  LOAD_GL(glDeleteBuffers);
  LOAD_GL(glBindBuffer);
  LOAD_GL(glBufferData);
  LOAD_GL(glBufferSubData);
  LOAD_GL(glGenVertexArrays);
  LOAD_GL(glDeleteVertexArrays);
  LOAD_GL(glBindVertexArray);
  LOAD_GL(glEnableVertexAttribArray);
  LOAD_GL(glVertexAttribPointer);
  LOAD_GL(glCreateShader);
  LOAD_GL(glDeleteShader);
  LOAD_GL(glShaderSource);
  LOAD_GL(glCompileShader);
  LOAD_GL(glGetShaderiv);
  LOAD_GL(glGetShaderInfoLog);
  LOAD_GL(glCreateProgram);
  LOAD_GL(glDeleteProgram);
  LOAD_GL(glAttachShader);
  LOAD_GL(glLinkProgram);
  LOAD_GL(glGetProgramiv);
  LOAD_GL(glGetProgramInfoLog);
  LOAD_GL(glUseProgram);
  LOAD_GL(glGetUniformLocation);
  LOAD_GL(glUniform1i);
  LOAD_GL(glUniform1f);
  LOAD_GL(glUniform2f);
  LOAD_GL(glUniform3f);
  LOAD_GL(glUniform4f);
  LOAD_GL(glUniform3fv);
  LOAD_GL(glUniform4fv);
  LOAD_GL(glUniformMatrix4fv);
  LOAD_GL(glUniformMatrix3fv);
  LOAD_GL(glGenFramebuffers);
  LOAD_GL(glDeleteFramebuffers);
  LOAD_GL(glBindFramebuffer);
  LOAD_GL(glFramebufferTexture2D);
  LOAD_GL(glFramebufferRenderbuffer);
  LOAD_GL(glCheckFramebufferStatus);
  LOAD_GL(glGenRenderbuffers);
  LOAD_GL(glDeleteRenderbuffers);
  LOAD_GL(glBindRenderbuffer);
  LOAD_GL(glRenderbufferStorage);
  LOAD_GL(glRenderbufferStorageMultisample);
  LOAD_GL(glBlitFramebuffer);
  LOAD_GL(glGenerateMipmap);
#undef LOAD_GL
  return true;
}

GLuint compile_shader(const GlFuncs& gl, GLenum type, const char* src, const char* label) {
  GLuint sh = gl.glCreateShader(type);
  gl.glShaderSource(sh, 1, &src, nullptr);
  gl.glCompileShader(sh);
  GLint ok = 0;
  gl.glGetShaderiv(sh, LX_GL_COMPILE_STATUS, &ok);
  if (!ok) {
    char log[1024]{};
    gl.glGetShaderInfoLog(sh, sizeof(log) - 1, nullptr, log);
    std::fprintf(stderr, "[LiGame GL] Shader compile error (%s): %s\n", label, log);
    gl.glDeleteShader(sh);
    return 0;
  }
  return sh;
}

GLuint link_program(const GlFuncs& gl, const char* vs_src, const char* fs_src, const char* label) {
  GLuint vs = compile_shader(gl, LX_GL_VERTEX_SHADER, vs_src, label);
  GLuint fs = compile_shader(gl, LX_GL_FRAGMENT_SHADER, fs_src, label);
  if (!vs || !fs) {
    if (vs) gl.glDeleteShader(vs);
    if (fs) gl.glDeleteShader(fs);
    return 0;
  }
  GLuint p = gl.glCreateProgram();
  gl.glAttachShader(p, vs);
  gl.glAttachShader(p, fs);
  gl.glLinkProgram(p);
  gl.glDeleteShader(vs);
  gl.glDeleteShader(fs);
  GLint ok = 0;
  gl.glGetProgramiv(p, LX_GL_LINK_STATUS, &ok);
  if (!ok) {
    char log[1024]{};
    gl.glGetProgramInfoLog(p, sizeof(log) - 1, nullptr, log);
    std::fprintf(stderr, "[LiGame GL] Program link error (%s): %s\n", label, log);
    gl.glDeleteProgram(p);
    return 0;
  }
  return p;
}

void build_default_texture(GlState& s) {
  constexpr int sz = 64;
  std::vector<uint8_t> rgba(sz * sz * 4, 255);
  for (int y = 0; y < sz; ++y) {
    for (int x = 0; x < sz; ++x) {
      // Subtle tileable micro-grain so untextured geometry never looks flat/plastic
      uint32_t h = static_cast<uint32_t>(x) * 374761393u + static_cast<uint32_t>(y) * 668265263u;
      h = (h ^ (h >> 13)) * 1274126177u;
      int n = static_cast<int>((h >> 24) & 31) - 15;
      uint8_t seam = (x == 0 || y == 0) ? 210 : 255;
      uint8_t v = static_cast<uint8_t>(std::clamp(static_cast<int>(seam) + n, 180, 255));
      size_t i = (static_cast<size_t>(y) * sz + x) * 4;
      rgba[i] = rgba[i + 1] = rgba[i + 2] = v;
      rgba[i + 3] = 255;
    }
  }
  s.gl.glActiveTexture(LX_GL_TEXTURE0);
  s.gl.glGenTextures(1, &s.default_tex);
  s.gl.glBindTexture(LX_GL_TEXTURE_2D, s.default_tex);
  s.gl.glPixelStorei(LX_GL_UNPACK_ALIGNMENT, 1);
  s.gl.glTexImage2D(LX_GL_TEXTURE_2D, 0, LX_GL_RGBA8, sz, sz, 0, LX_GL_RGBA, LX_GL_UNSIGNED_BYTE, rgba.data());
  s.gl.glGenerateMipmap(LX_GL_TEXTURE_2D);
  s.gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_WRAP_S, LX_GL_REPEAT);
  s.gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_WRAP_T, LX_GL_REPEAT);
  s.gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_MIN_FILTER, LX_GL_LINEAR_MIPMAP_LINEAR);
  s.gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_MAG_FILTER, LX_GL_LINEAR);
}

void destroy_framebuffers(GlState& s) {
  auto& gl = s.gl;
  if (s.msaa_fbo) { gl.glDeleteFramebuffers(1, &s.msaa_fbo); s.msaa_fbo = 0; }
  if (s.msaa_color_rb) { gl.glDeleteRenderbuffers(1, &s.msaa_color_rb); s.msaa_color_rb = 0; }
  if (s.msaa_depth_rb) { gl.glDeleteRenderbuffers(1, &s.msaa_depth_rb); s.msaa_depth_rb = 0; }
  if (s.resolve_fbo) { gl.glDeleteFramebuffers(1, &s.resolve_fbo); s.resolve_fbo = 0; }
  if (s.resolve_tex) { gl.glDeleteTextures(1, &s.resolve_tex); s.resolve_tex = 0; }
  if (s.resolve_depth_rb) { gl.glDeleteRenderbuffers(1, &s.resolve_depth_rb); s.resolve_depth_rb = 0; }
  for (int i = 0; i < 2; ++i) {
    if (s.bloom_fbo[i]) { gl.glDeleteFramebuffers(1, &s.bloom_fbo[i]); s.bloom_fbo[i] = 0; }
    if (s.bloom_tex[i]) { gl.glDeleteTextures(1, &s.bloom_tex[i]); s.bloom_tex[i] = 0; }
  }
  s.fb_w = s.fb_h = 0;
  s.fb_samples = -1;
}

bool ensure_framebuffers(GlState& s, int w, int h, int want_samples) {
  w = std::max(16, w);
  h = std::max(16, h);
  int use_samples = std::clamp(want_samples, 0, s.samples > 0 ? s.samples : 4);
  if (s.fb_w == w && s.fb_h == h && s.fb_samples == use_samples && s.resolve_fbo) {
    return true;
  }
  destroy_framebuffers(s);
  auto& gl = s.gl;

  // Non-MSAA resolve HDR texture
  gl.glGenTextures(1, &s.resolve_tex);
  gl.glBindTexture(LX_GL_TEXTURE_2D, s.resolve_tex);
  gl.glTexImage2D(LX_GL_TEXTURE_2D, 0, LX_GL_RGBA16F, w, h, 0, LX_GL_RGBA, LX_GL_FLOAT, nullptr);
  gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_MIN_FILTER, LX_GL_LINEAR);
  gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_MAG_FILTER, LX_GL_LINEAR);
  gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_WRAP_S, LX_GL_CLAMP_TO_EDGE);
  gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_WRAP_T, LX_GL_CLAMP_TO_EDGE);

  gl.glGenFramebuffers(1, &s.resolve_fbo);
  gl.glBindFramebuffer(LX_GL_FRAMEBUFFER, s.resolve_fbo);
  gl.glFramebufferTexture2D(LX_GL_FRAMEBUFFER, LX_GL_COLOR_ATTACHMENT0, LX_GL_TEXTURE_2D, s.resolve_tex, 0);
  gl.glGenRenderbuffers(1, &s.resolve_depth_rb);
  gl.glBindRenderbuffer(LX_GL_RENDERBUFFER, s.resolve_depth_rb);
  gl.glRenderbufferStorage(LX_GL_RENDERBUFFER, LX_GL_DEPTH_COMPONENT24, w, h);
  gl.glFramebufferRenderbuffer(LX_GL_FRAMEBUFFER, LX_GL_DEPTH_ATTACHMENT, LX_GL_RENDERBUFFER, s.resolve_depth_rb);
  if (gl.glCheckFramebufferStatus(LX_GL_FRAMEBUFFER) != LX_GL_FRAMEBUFFER_COMPLETE) {
    gl.glBindFramebuffer(LX_GL_FRAMEBUFFER, 0);
    return false;
  }

  // Optional 4x MSAA HDR renderbuffer FBO (for crisp anti-aliased edges on GPU)
  if (use_samples > 0) {
    GLint max_s = 0;
    gl.glGetIntegerv(0x8D57 /* GL_MAX_SAMPLES */, &max_s);
    if (use_samples > max_s) use_samples = max_s;
  }
  if (use_samples > 1) {
    gl.glGenFramebuffers(1, &s.msaa_fbo);
    gl.glBindFramebuffer(LX_GL_FRAMEBUFFER, s.msaa_fbo);
    gl.glGenRenderbuffers(1, &s.msaa_color_rb);
    gl.glBindRenderbuffer(LX_GL_RENDERBUFFER, s.msaa_color_rb);
    gl.glRenderbufferStorageMultisample(LX_GL_RENDERBUFFER, use_samples, LX_GL_RGBA16F, w, h);
    gl.glFramebufferRenderbuffer(LX_GL_FRAMEBUFFER, LX_GL_COLOR_ATTACHMENT0, LX_GL_RENDERBUFFER, s.msaa_color_rb);

    gl.glGenRenderbuffers(1, &s.msaa_depth_rb);
    gl.glBindRenderbuffer(LX_GL_RENDERBUFFER, s.msaa_depth_rb);
    gl.glRenderbufferStorageMultisample(LX_GL_RENDERBUFFER, use_samples, LX_GL_DEPTH_COMPONENT24, w, h);
    gl.glFramebufferRenderbuffer(LX_GL_FRAMEBUFFER, LX_GL_DEPTH_ATTACHMENT, LX_GL_RENDERBUFFER, s.msaa_depth_rb);

    if (gl.glCheckFramebufferStatus(LX_GL_FRAMEBUFFER) != LX_GL_FRAMEBUFFER_COMPLETE) {
      gl.glDeleteFramebuffers(1, &s.msaa_fbo); s.msaa_fbo = 0;
      gl.glDeleteRenderbuffers(1, &s.msaa_color_rb); s.msaa_color_rb = 0;
      gl.glDeleteRenderbuffers(1, &s.msaa_depth_rb); s.msaa_depth_rb = 0;
      use_samples = 0;
    }
  } else {
    use_samples = 0;
  }

  // Quarter-res ping-pong HDR bloom FBOs
  s.bloom_w = std::max(8, w / 4);
  s.bloom_h = std::max(8, h / 4);
  for (int i = 0; i < 2; ++i) {
    gl.glGenTextures(1, &s.bloom_tex[i]);
    gl.glBindTexture(LX_GL_TEXTURE_2D, s.bloom_tex[i]);
    gl.glTexImage2D(LX_GL_TEXTURE_2D, 0, LX_GL_RGBA16F, s.bloom_w, s.bloom_h, 0, LX_GL_RGBA, LX_GL_FLOAT, nullptr);
    gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_MIN_FILTER, LX_GL_LINEAR);
    gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_MAG_FILTER, LX_GL_LINEAR);
    gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_WRAP_S, LX_GL_CLAMP_TO_EDGE);
    gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_WRAP_T, LX_GL_CLAMP_TO_EDGE);

    gl.glGenFramebuffers(1, &s.bloom_fbo[i]);
    gl.glBindFramebuffer(LX_GL_FRAMEBUFFER, s.bloom_fbo[i]);
    gl.glFramebufferTexture2D(LX_GL_FRAMEBUFFER, LX_GL_COLOR_ATTACHMENT0, LX_GL_TEXTURE_2D, s.bloom_tex[i], 0);
  }

  gl.glBindFramebuffer(LX_GL_FRAMEBUFFER, 0);
  s.fb_w = w;
  s.fb_h = h;
  s.fb_samples = use_samples;
  return true;
}

bool ensure_shadow_map(GlState& s, int res) {
  res = std::clamp(res, 128, 2048);
  if (s.shadow_fbo && s.shadow_res == res) return true;
  auto& gl = s.gl;
  if (s.shadow_fbo) { gl.glDeleteFramebuffers(1, &s.shadow_fbo); s.shadow_fbo = 0; }
  if (s.shadow_tex) { gl.glDeleteTextures(1, &s.shadow_tex); s.shadow_tex = 0; }

  gl.glGenTextures(1, &s.shadow_tex);
  gl.glBindTexture(LX_GL_TEXTURE_2D, s.shadow_tex);
  gl.glTexImage2D(LX_GL_TEXTURE_2D, 0, LX_GL_DEPTH_COMPONENT24, res, res, 0, LX_GL_DEPTH_COMPONENT, LX_GL_FLOAT, nullptr);
  gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_MIN_FILTER, LX_GL_NEAREST);
  gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_MAG_FILTER, LX_GL_NEAREST);
  gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_WRAP_S, LX_GL_CLAMP_TO_BORDER);
  gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_WRAP_T, LX_GL_CLAMP_TO_BORDER);
  float border[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  gl.glTexParameterfv(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_BORDER_COLOR, border);

  gl.glGenFramebuffers(1, &s.shadow_fbo);
  gl.glBindFramebuffer(LX_GL_FRAMEBUFFER, s.shadow_fbo);
  gl.glFramebufferTexture2D(LX_GL_FRAMEBUFFER, LX_GL_DEPTH_ATTACHMENT, LX_GL_TEXTURE_2D, s.shadow_tex, 0);
  gl.glDrawBuffer(LX_GL_NONE);
  gl.glReadBuffer(LX_GL_NONE);
  bool ok = (gl.glCheckFramebufferStatus(LX_GL_FRAMEBUFFER) == LX_GL_FRAMEBUFFER_COMPLETE);
  gl.glBindFramebuffer(LX_GL_FRAMEBUFFER, 0);
  s.shadow_res = ok ? res : 0;
  return ok;
}

void setup_vertex_attribs(const GlFuncs& gl) {
  constexpr GLsizei stride = static_cast<GLsizei>(sizeof(GpuVertex));
  gl.glEnableVertexAttribArray(0);
  gl.glVertexAttribPointer(0, 3, LX_GL_FLOAT, LX_GL_FALSE, stride, reinterpret_cast<void*>(offsetof(GpuVertex, px)));
  gl.glEnableVertexAttribArray(1);
  gl.glVertexAttribPointer(1, 3, LX_GL_FLOAT, LX_GL_FALSE, stride, reinterpret_cast<void*>(offsetof(GpuVertex, nx)));
  gl.glEnableVertexAttribArray(2);
  gl.glVertexAttribPointer(2, 2, LX_GL_FLOAT, LX_GL_FALSE, stride, reinterpret_cast<void*>(offsetof(GpuVertex, u)));
  gl.glEnableVertexAttribArray(3);
  gl.glVertexAttribPointer(3, 3, LX_GL_FLOAT, LX_GL_FALSE, stride, reinterpret_cast<void*>(offsetof(GpuVertex, r)));
}

bool same_material(const GpuMaterial& a, const GpuMaterial& b) {
  return a.tex_id == b.tex_id &&
         a.allow_cull == b.allow_cull &&
         a.unlit == b.unlit &&
         a.cast_shadow == b.cast_shadow &&
         std::fabs(a.roughness - b.roughness) < 1e-4f &&
         std::fabs(a.metallic - b.metallic) < 1e-4f &&
         std::fabs(a.emissive - b.emissive) < 1e-4f;
}

void apply_material_uniforms(GlState& s, const GpuMaterial& mat, bool global_cull, bool wireframe) {
  auto& gl = s.gl;
  GLuint tex_obj = s.default_tex;
  int has_tex = 0;
  if (mat.tex_id > 0) {
    auto it = s.textures.find(mat.tex_id);
    if (it != s.textures.end() && it->second.gl_id) {
      tex_obj = it->second.gl_id;
      has_tex = 1;
    }
  }
  gl.glActiveTexture(LX_GL_TEXTURE0);
  gl.glBindTexture(LX_GL_TEXTURE_2D, tex_obj);
  gl.glUniform1i(s.u_sc_has_tex, has_tex);
  gl.glUniform1f(s.u_sc_rough, mat.roughness);
  gl.glUniform1f(s.u_sc_metal, mat.metallic);
  gl.glUniform1f(s.u_sc_emiss, mat.emissive);
  gl.glUniform1i(s.u_sc_unlit, mat.unlit ? 1 : 0);
  gl.glUniform1i(s.u_sc_dsided, mat.allow_cull ? 0 : 1);

  if (mat.allow_cull && global_cull && !wireframe) {
    gl.glEnable(LX_GL_CULL_FACE);
    gl.glCullFace(LX_GL_BACK);
  } else {
    gl.glDisable(LX_GL_CULL_FACE);
  }
}

bool create_wgl_core_context(GlState& s, HWND hwnd) {
  HMODULE dll = LoadLibraryA("opengl32.dll");
  if (!dll) return false;
  s.gl.dll = dll;
  auto fn_create = reinterpret_cast<PFN_wglCreateContext>(GetProcAddress(dll, "wglCreateContext"));
  auto fn_delete = reinterpret_cast<PFN_wglDeleteContext>(GetProcAddress(dll, "wglDeleteContext"));
  auto fn_make = reinterpret_cast<PFN_wglMakeCurrent>(GetProcAddress(dll, "wglMakeCurrent"));
  auto fn_proc = reinterpret_cast<PFN_wglGetProcAddress>(GetProcAddress(dll, "wglGetProcAddress"));
  if (!fn_create || !fn_delete || !fn_make || !fn_proc) return false;

  // Step 1: Tiny hidden dummy window to query WGL_ARB_pixel_format & WGL_ARB_create_context
  HINSTANCE hi = GetModuleHandleA(nullptr);
  static bool dummy_cls_reg = false;
  if (!dummy_cls_reg) {
    WNDCLASSA wc{};
    wc.style = CS_OWNDC;
    wc.lpfnWndProc = DefWindowProcA;
    wc.hInstance = hi;
    wc.lpszClassName = "LityxGLDummy";
    RegisterClassA(&wc);
    dummy_cls_reg = true;
  }
  PFN_wglChoosePixelFormatARB choose_pf = nullptr;
  PFN_wglCreateContextAttribsARB create_ctx_arb = nullptr;

  HWND dummy = CreateWindowExA(0, "LityxGLDummy", "", WS_OVERLAPPEDWINDOW,
                               0, 0, 1, 1, nullptr, nullptr, hi, nullptr);
  if (dummy) {
    HDC ddc = GetDC(dummy);
    if (ddc) {
      PIXELFORMATDESCRIPTOR dpfd{};
      dpfd.nSize = sizeof(dpfd);
      dpfd.nVersion = 1;
      dpfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
      dpfd.iPixelType = PFD_TYPE_RGBA;
      dpfd.cColorBits = 32;
      dpfd.cDepthBits = 24;
      int dpf = ChoosePixelFormat(ddc, &dpfd);
      if (dpf && SetPixelFormat(ddc, dpf, &dpfd)) {
        HGLRC drc = fn_create(ddc);
        if (drc && fn_make(ddc, drc)) {
          choose_pf = reinterpret_cast<PFN_wglChoosePixelFormatARB>(reinterpret_cast<void*>(fn_proc("wglChoosePixelFormatARB")));
          create_ctx_arb = reinterpret_cast<PFN_wglCreateContextAttribsARB>(reinterpret_cast<void*>(fn_proc("wglCreateContextAttribsARB")));
          fn_make(nullptr, nullptr);
        }
        if (drc) fn_delete(drc);
      }
      ReleaseDC(dummy, ddc);
    }
    DestroyWindow(dummy);
  }

  // Step 2: Set pixel format on real game window (try 4x MSAA -> 2x MSAA -> 0x)
  HDC hdc = GetDC(hwnd);
  if (!hdc) return false;

  int pf = 0;
  int chosen_samples = 0;
  PIXELFORMATDESCRIPTOR pfd{};
  pfd.nSize = sizeof(pfd);
  pfd.nVersion = 1;
  pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
  pfd.iPixelType = PFD_TYPE_RGBA;
  pfd.cColorBits = 32;
  pfd.cAlphaBits = 8;
  pfd.cDepthBits = 24;
  pfd.cStencilBits = 8;
  pfd.iLayerType = PFD_MAIN_PLANE;

  if (choose_pf) {
    const int try_samples[3] = {4, 2, 0};
    for (int smp : try_samples) {
      int attribs[] = {
          LX_WGL_DRAW_TO_WINDOW_ARB, 1,
          LX_WGL_SUPPORT_OPENGL_ARB, 1,
          LX_WGL_DOUBLE_BUFFER_ARB,  1,
          LX_WGL_PIXEL_TYPE_ARB,     LX_WGL_TYPE_RGBA_ARB,
          LX_WGL_COLOR_BITS_ARB,     32,
          LX_WGL_DEPTH_BITS_ARB,     24,
          LX_WGL_STENCIL_BITS_ARB,   8,
          LX_WGL_SAMPLE_BUFFERS_ARB, smp > 0 ? 1 : 0,
          LX_WGL_SAMPLES_ARB,        smp,
          0
      };
      UINT count = 0;
      int cand = 0;
      if (choose_pf(hdc, attribs, nullptr, 1, &cand, &count) && count > 0 && cand > 0) {
        pf = cand;
        chosen_samples = smp;
        DescribePixelFormat(hdc, pf, sizeof(pfd), &pfd);
        break;
      }
    }
  }
  if (!pf) {
    pf = ChoosePixelFormat(hdc, &pfd);
    chosen_samples = 0;
  }
  if (!pf || !SetPixelFormat(hdc, pf, &pfd)) {
    ReleaseDC(hwnd, hdc);
    return false;
  }

  // Step 3: Create OpenGL 3.3 Core context (with fallback to legacy context if ARB unavailable)
  HGLRC hglrc = nullptr;
  if (create_ctx_arb) {
    const int ctx_attribs[] = {
        LX_WGL_CONTEXT_MAJOR_ARB,   3,
        LX_WGL_CONTEXT_MINOR_ARB,   3,
        LX_WGL_CONTEXT_PROFILE_ARB, LX_WGL_CONTEXT_CORE_BIT_ARB,
        0
    };
    hglrc = create_ctx_arb(hdc, nullptr, ctx_attribs);
  }
  if (!hglrc) {
    hglrc = fn_create(hdc);
  }
  if (!hglrc || !fn_make(hdc, hglrc)) {
    if (hglrc) fn_delete(hglrc);
    ReleaseDC(hwnd, hdc);
    return false;
  }

  s.hwnd = hwnd;
  s.hdc = hdc;
  s.hglrc = hglrc;
  s.samples = chosen_samples > 0 ? chosen_samples : 4;
  return true;
}

} // namespace

bool init(void* native_hwnd, int width, int height) {
  shutdown();
  if (!native_hwnd) return false;
  auto& s = S();
  HWND hwnd = static_cast<HWND>(native_hwnd);

  if (!create_wgl_core_context(s, hwnd)) {
    shutdown();
    return false;
  }
  if (!load_gl_core(s.gl)) {
    shutdown();
    return false;
  }

  auto& gl = s.gl;
  gl.glGetFloatv(LX_GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &s.max_anisotropy);
  if (s.max_anisotropy < 1.0f || s.max_anisotropy > 16.0f) s.max_anisotropy = 1.0f;

  // Compile all GLSL 330 Core programs
  s.prog_sky = link_program(gl, kFullQuadVS, kSkyFS, "sky");
  s.prog_shadow = link_program(gl, kShadowVS, kShadowFS, "shadow");
  s.prog_scene = link_program(gl, kSceneVS, kSceneFS, "scene");
  s.prog_line = link_program(gl, kLineVS, kLineFS, "line");
  s.prog_bloom_ext = link_program(gl, kFullQuadVS, kBloomExtractFS, "bloom_extract");
  s.prog_bloom_blur = link_program(gl, kFullQuadVS, kBloomBlurFS, "bloom_blur");
  s.prog_comp = link_program(gl, kFullQuadVS, kCompositeFS, "composite");
  s.prog_hud = link_program(gl, kFullQuadVS, kHudFS, "hud");

  if (!s.prog_sky || !s.prog_shadow || !s.prog_scene || !s.prog_line ||
      !s.prog_bloom_ext || !s.prog_bloom_blur || !s.prog_comp || !s.prog_hud) {
    shutdown();
    return false;
  }

  // Cache scene shader uniform locations
  s.u_sc_vp = gl.glGetUniformLocation(s.prog_scene, "u_view_proj");
  s.u_sc_model = gl.glGetUniformLocation(s.prog_scene, "u_model");
  s.u_sc_nmat = gl.glGetUniformLocation(s.prog_scene, "u_normal_mat");
  s.u_sc_lvp = gl.glGetUniformLocation(s.prog_scene, "u_light_vp");
  s.u_sc_tex = gl.glGetUniformLocation(s.prog_scene, "u_tex");
  s.u_sc_smap = gl.glGetUniformLocation(s.prog_scene, "u_shadow_map");
  s.u_sc_has_tex = gl.glGetUniformLocation(s.prog_scene, "u_has_tex");
  s.u_sc_rough = gl.glGetUniformLocation(s.prog_scene, "u_roughness");
  s.u_sc_metal = gl.glGetUniformLocation(s.prog_scene, "u_metallic");
  s.u_sc_emiss = gl.glGetUniformLocation(s.prog_scene, "u_emissive");
  s.u_sc_unlit = gl.glGetUniformLocation(s.prog_scene, "u_unlit");
  s.u_sc_dsided = gl.glGetUniformLocation(s.prog_scene, "u_double_sided");
  s.u_sc_cam = gl.glGetUniformLocation(s.prog_scene, "u_cam_pos");
  s.u_sc_amb_i = gl.glGetUniformLocation(s.prog_scene, "u_ambient_int");
  s.u_sc_amb_c = gl.glGetUniformLocation(s.prog_scene, "u_ambient_col");
  s.u_sc_ldir = gl.glGetUniformLocation(s.prog_scene, "u_light_dir");
  s.u_sc_lcol = gl.glGetUniformLocation(s.prog_scene, "u_light_col");
  s.u_sc_lint = gl.glGetUniformLocation(s.prog_scene, "u_light_int");
  s.u_sc_sh_on = gl.glGetUniformLocation(s.prog_scene, "u_shadows_on");
  s.u_sc_sh_tx = gl.glGetUniformLocation(s.prog_scene, "u_shadow_texel");
  s.u_sc_pt_cnt = gl.glGetUniformLocation(s.prog_scene, "u_point_count");
  s.u_sc_pt_pr = gl.glGetUniformLocation(s.prog_scene, "u_point_pos_rad");
  s.u_sc_pt_ci = gl.glGetUniformLocation(s.prog_scene, "u_point_col_int");
  s.u_sc_fog_on = gl.glGetUniformLocation(s.prog_scene, "u_fog_on");
  s.u_sc_fog_s = gl.glGetUniformLocation(s.prog_scene, "u_fog_start");
  s.u_sc_fog_e = gl.glGetUniformLocation(s.prog_scene, "u_fog_end");
  s.u_sc_fog_c = gl.glGetUniformLocation(s.prog_scene, "u_fog_col");

  // Fullscreen quad VAO
  gl.glGenVertexArrays(1, &s.quad_vao);

  // Dynamic triangle streaming VAO/VBO
  gl.glGenVertexArrays(1, &s.dyn_vao);
  gl.glGenBuffers(1, &s.dyn_vbo);
  gl.glBindVertexArray(s.dyn_vao);
  gl.glBindBuffer(LX_GL_ARRAY_BUFFER, s.dyn_vbo);
  setup_vertex_attribs(gl);

  // Dynamic 3D line streaming VAO/VBO (pos.xyz, color.rgb)
  gl.glGenVertexArrays(1, &s.line_vao);
  gl.glGenBuffers(1, &s.line_vbo);
  gl.glBindVertexArray(s.line_vao);
  gl.glBindBuffer(LX_GL_ARRAY_BUFFER, s.line_vbo);
  gl.glEnableVertexAttribArray(0);
  gl.glVertexAttribPointer(0, 3, LX_GL_FLOAT, LX_GL_FALSE, 6 * sizeof(float), reinterpret_cast<void*>(0));
  gl.glEnableVertexAttribArray(1);
  gl.glVertexAttribPointer(1, 3, LX_GL_FLOAT, LX_GL_FALSE, 6 * sizeof(float), reinterpret_cast<void*>(3 * sizeof(float)));
  gl.glBindVertexArray(0);

  build_default_texture(s);

  gl.glFrontFace(LX_GL_CCW);
  gl.glEnable(LX_GL_MULTISAMPLE);
  gl.glPixelStorei(LX_GL_UNPACK_ALIGNMENT, 1);
  gl.glPixelStorei(LX_GL_PACK_ALIGNMENT, 1);
  if (gl.wglSwapIntervalEXT) {
    gl.wglSwapIntervalEXT(0); // unlocked FPS by default; game controls limit_fps()
    s.last_swap_interval = 0;
  }

  ensure_framebuffers(s, width, height, 4);
  ensure_shadow_map(s, 1024);

  const char* ver = reinterpret_cast<const char*>(gl.glGetString(LX_GL_VERSION));
  const char* ren = reinterpret_cast<const char*>(gl.glGetString(LX_GL_RENDERER));
  char buf[256]{};
  std::snprintf(buf, sizeof(buf), "OpenGL %s | %s | %dx MSAA",
                ver ? ver : "3.3", ren ? ren : "GPU", s.fb_samples > 1 ? s.fb_samples : 1);
  s.info = buf;
  s.active = true;
  return true;
}

void shutdown() {
  auto& s = S();
  if (s.hdc && s.hglrc && s.gl.wglMakeCurrent) {
    s.gl.wglMakeCurrent(s.hdc, s.hglrc);
    destroy_framebuffers(s);
    if (s.shadow_fbo) { s.gl.glDeleteFramebuffers(1, &s.shadow_fbo); s.shadow_fbo = 0; }
    if (s.shadow_tex) { s.gl.glDeleteTextures(1, &s.shadow_tex); s.shadow_tex = 0; }
    if (s.hud_tex) { s.gl.glDeleteTextures(1, &s.hud_tex); s.hud_tex = 0; }
    if (s.default_tex) { s.gl.glDeleteTextures(1, &s.default_tex); s.default_tex = 0; }
    for (auto& kv : s.textures) {
      if (kv.second.gl_id) s.gl.glDeleteTextures(1, &kv.second.gl_id);
    }
    s.textures.clear();
    for (auto& kv : s.meshes) {
      if (kv.second.vao) s.gl.glDeleteVertexArrays(1, &kv.second.vao);
      if (kv.second.vbo) s.gl.glDeleteBuffers(1, &kv.second.vbo);
    }
    s.meshes.clear();
    if (s.quad_vao) { s.gl.glDeleteVertexArrays(1, &s.quad_vao); s.quad_vao = 0; }
    if (s.dyn_vao) { s.gl.glDeleteVertexArrays(1, &s.dyn_vao); s.dyn_vao = 0; }
    if (s.dyn_vbo) { s.gl.glDeleteBuffers(1, &s.dyn_vbo); s.dyn_vbo = 0; }
    if (s.line_vao) { s.gl.glDeleteVertexArrays(1, &s.line_vao); s.line_vao = 0; }
    if (s.line_vbo) { s.gl.glDeleteBuffers(1, &s.line_vbo); s.line_vbo = 0; }
    auto del_prog = [&](GLuint& p) { if (p) { s.gl.glDeleteProgram(p); p = 0; } };
    del_prog(s.prog_sky); del_prog(s.prog_shadow); del_prog(s.prog_scene); del_prog(s.prog_line);
    del_prog(s.prog_bloom_ext); del_prog(s.prog_bloom_blur); del_prog(s.prog_comp); del_prog(s.prog_hud);
  }
  if (s.gl.wglMakeCurrent) s.gl.wglMakeCurrent(nullptr, nullptr);
  if (s.hglrc && s.gl.wglDeleteContext) s.gl.wglDeleteContext(s.hglrc);
  if (s.hwnd && s.hdc) ReleaseDC(s.hwnd, s.hdc);
  s.textures.clear();
  s.meshes.clear();
  s.hwnd = nullptr;
  s.hdc = nullptr;
  s.hglrc = nullptr;
  s.active = false;
  s.dyn_vbo_cap = 0;
  s.line_vbo_cap = 0;
  s.hud_w = s.hud_h = 0;
  s.shadow_res = 0;
  s.bloom_w = s.bloom_h = 0;
  s.fb_w = s.fb_h = 0;
  s.fb_samples = -1;
  s.last_swap_interval = -1;
}

bool is_active() { return S().active; }

const char* renderer_info() { return S().info.c_str(); }

bool upload_texture(int64_t tex_id, int width, int height, const uint8_t* rgba, uint64_t version) {
  auto& s = S();
  if (!s.active || tex_id <= 0 || width <= 0 || height <= 0 || !rgba) return false;
  auto& entry = s.textures[tex_id];
  if (entry.gl_id && entry.width == width && entry.height == height && entry.version == version) {
    return true;
  }
  auto& gl = s.gl;
  gl.glActiveTexture(LX_GL_TEXTURE0);
  if (!entry.gl_id) gl.glGenTextures(1, &entry.gl_id);
  gl.glBindTexture(LX_GL_TEXTURE_2D, entry.gl_id);
  gl.glPixelStorei(LX_GL_UNPACK_ALIGNMENT, 1);
  gl.glTexImage2D(LX_GL_TEXTURE_2D, 0, LX_GL_RGBA8, width, height, 0, LX_GL_RGBA, LX_GL_UNSIGNED_BYTE, rgba);
  gl.glGenerateMipmap(LX_GL_TEXTURE_2D);
  gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_WRAP_S, LX_GL_REPEAT);
  gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_WRAP_T, LX_GL_REPEAT);
  gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_MIN_FILTER, LX_GL_LINEAR_MIPMAP_LINEAR);
  gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_MAG_FILTER, LX_GL_LINEAR);
  if (s.max_anisotropy > 1.0f) {
    gl.glTexParameterf(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_MAX_ANISOTROPY_EXT, std::min(8.0f, s.max_anisotropy));
  }
  entry.width = width;
  entry.height = height;
  entry.version = version;
  return true;
}

void delete_texture(int64_t tex_id) {
  auto& s = S();
  if (!s.active) return;
  auto it = s.textures.find(tex_id);
  if (it != s.textures.end()) {
    if (it->second.gl_id) s.gl.glDeleteTextures(1, &it->second.gl_id);
    s.textures.erase(it);
  }
}

bool upload_mesh(int64_t mesh_id, const GpuVertex* verts, size_t vert_count, uint64_t version) {
  auto& s = S();
  if (!s.active || mesh_id < 0) return false;
  auto& entry = s.meshes[mesh_id];
  if (entry.vao && entry.version == version && entry.vert_count == static_cast<GLsizei>(vert_count)) {
    return true;
  }
  auto& gl = s.gl;
  if (!entry.vao) {
    gl.glGenVertexArrays(1, &entry.vao);
    gl.glGenBuffers(1, &entry.vbo);
  }
  gl.glBindVertexArray(entry.vao);
  gl.glBindBuffer(LX_GL_ARRAY_BUFFER, entry.vbo);
  if (vert_count > 0 && verts) {
    gl.glBufferData(LX_GL_ARRAY_BUFFER,
                    static_cast<GLsizeiptr>(vert_count * sizeof(GpuVertex)),
                    verts, LX_GL_STATIC_DRAW);
  } else {
    gl.glBufferData(LX_GL_ARRAY_BUFFER, 0, nullptr, LX_GL_STATIC_DRAW);
  }
  setup_vertex_attribs(gl);
  gl.glBindVertexArray(0);
  entry.vert_count = static_cast<GLsizei>(vert_count);
  entry.version = version;
  return true;
}

void delete_mesh(int64_t mesh_id) {
  auto& s = S();
  if (!s.active) return;
  auto it = s.meshes.find(mesh_id);
  if (it != s.meshes.end()) {
    if (it->second.vao) s.gl.glDeleteVertexArrays(1, &it->second.vao);
    if (it->second.vbo) s.gl.glDeleteBuffers(1, &it->second.vbo);
    s.meshes.erase(it);
  }
}

void render_3d_frame(const GpuFrameParams& params,
                     const GpuTri* tris, size_t tri_count,
                     const GpuMeshDraw* mesh_draws, size_t mesh_draw_count,
                     const GpuLine* lines, size_t line_count) {
  auto& s = S();
  if (!s.active) return;
  auto& gl = s.gl;

  const int rw = std::max(16, params.width);
  const int rh = std::max(16, params.height);
  const int want_samples = (params.aa_mode >= 1) ? 4 : 0;
  if (!ensure_framebuffers(s, rw, rh, want_samples)) return;

  // Build batch ranges & upload dynamic triangles once
  s.batch_verts.clear();
  s.batch_ranges.clear();
  if (tri_count > 0 && tris) {
    s.batch_verts.reserve(tri_count * 3);
    for (size_t i = 0; i < tri_count; ++i) {
      if (s.batch_ranges.empty() || !same_material(s.batch_ranges.back().mat, tris[i].mat)) {
        s.batch_ranges.push_back({s.batch_verts.size(), 0, tris[i].mat});
      }
      s.batch_verts.push_back(tris[i].v[0]);
      s.batch_verts.push_back(tris[i].v[1]);
      s.batch_verts.push_back(tris[i].v[2]);
      s.batch_ranges.back().count += 3;
    }
    gl.glBindBuffer(LX_GL_ARRAY_BUFFER, s.dyn_vbo);
    size_t bytes = s.batch_verts.size() * sizeof(GpuVertex);
    if (bytes > s.dyn_vbo_cap) {
      gl.glBufferData(LX_GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(bytes), s.batch_verts.data(), LX_GL_DYNAMIC_DRAW);
      s.dyn_vbo_cap = bytes;
    } else {
      // Orphan buffer to prevent GPU/CPU stall
      gl.glBufferData(LX_GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(s.dyn_vbo_cap), nullptr, LX_GL_DYNAMIC_DRAW);
      gl.glBufferSubData(LX_GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(bytes), s.batch_verts.data());
    }
  }

  Mat4 view = build_view_matrix(params);
  Mat4 proj = build_proj_matrix(params);
  Mat4 vp = Mat4::mul(proj, view);
  Mat4 light_vp = build_shadow_vp(params);
  Mat4 ident = Mat4::identity();
  Mat3 ident_n = Mat3::from_mat4_normal(ident);

  // ---------- PASS 0: Directional Shadow Map ----------
  bool shadows_active = params.shadows_enabled && !params.wireframe &&
                        (tri_count > 0 || mesh_draw_count > 0) &&
                        ensure_shadow_map(s, std::max(params.shadow_res, 512));
  if (shadows_active) {
    gl.glBindFramebuffer(LX_GL_FRAMEBUFFER, s.shadow_fbo);
    gl.glViewport(0, 0, s.shadow_res, s.shadow_res);
    gl.glClear(LX_GL_DEPTH_BUFFER_BIT);
    gl.glEnable(LX_GL_DEPTH_TEST);
    gl.glDepthFunc(LX_GL_LESS);
    gl.glDepthMask(LX_GL_TRUE);
    gl.glDisable(LX_GL_BLEND);
    gl.glDisable(LX_GL_CULL_FACE);
    gl.glEnable(LX_GL_POLYGON_OFFSET_FILL);
    gl.glPolygonOffset(2.0f, 3.0f);
    gl.glPolygonMode(LX_GL_FRONT_AND_BACK, LX_GL_FILL);

    gl.glUseProgram(s.prog_shadow);
    GLint u_lvp = gl.glGetUniformLocation(s.prog_shadow, "u_light_vp");
    GLint u_mdl = gl.glGetUniformLocation(s.prog_shadow, "u_model");
    gl.glUniformMatrix4fv(u_lvp, 1, LX_GL_FALSE, light_vp.m);

    // Shadow-cast dynamic triangles
    if (!s.batch_ranges.empty()) {
      gl.glUniformMatrix4fv(u_mdl, 1, LX_GL_FALSE, ident.m);
      gl.glBindVertexArray(s.dyn_vao);
      for (const auto& br : s.batch_ranges) {
        if (!br.mat.cast_shadow || br.mat.unlit) continue;
        gl.glDrawArrays(LX_GL_TRIANGLES, static_cast<GLint>(br.start), static_cast<GLsizei>(br.count));
      }
    }
    // Shadow-cast VRAM-cached meshes (4x4 uniform only!)
    for (size_t i = 0; i < mesh_draw_count; ++i) {
      const auto& md = mesh_draws[i];
      if (!md.mat.cast_shadow || md.mat.unlit) continue;
      auto it = s.meshes.find(md.mesh_id);
      if (it == s.meshes.end() || !it->second.vao || it->second.vert_count <= 0) continue;
      Mat4 mdl = build_model_matrix(md.tx, md.ty, md.tz, md.rx, md.ry, md.rz, md.sx, md.sy, md.sz);
      gl.glUniformMatrix4fv(u_mdl, 1, LX_GL_FALSE, mdl.m);
      gl.glBindVertexArray(it->second.vao);
      gl.glDrawArrays(LX_GL_TRIANGLES, 0, it->second.vert_count);
    }
    gl.glDisable(LX_GL_POLYGON_OFFSET_FILL);
  }

  // ---------- PASS 1: HDR Scene (4x MSAA if active) ----------
  gl.glBindFramebuffer(LX_GL_FRAMEBUFFER, s.msaa_fbo ? s.msaa_fbo : s.resolve_fbo);
  gl.glViewport(0, 0, rw, rh);
  gl.glClear(LX_GL_DEPTH_BUFFER_BIT);
  gl.glDisable(LX_GL_BLEND);
  gl.glPolygonMode(LX_GL_FRONT_AND_BACK, LX_GL_FILL);

  // Fullscreen GPU Sky + Sun Corona
  {
    gl.glDisable(LX_GL_DEPTH_TEST);
    gl.glDepthMask(LX_GL_FALSE);
    gl.glDisable(LX_GL_CULL_FACE);
    gl.glUseProgram(s.prog_sky);
    gl.glUniform2f(gl.glGetUniformLocation(s.prog_sky, "u_res"), static_cast<float>(rw), static_cast<float>(rh));
    gl.glUniform1f(gl.glGetUniformLocation(s.prog_sky, "u_fov_deg"), static_cast<float>(params.cam_fov));
    gl.glUniform1f(gl.glGetUniformLocation(s.prog_sky, "u_pitch_deg"), static_cast<float>(params.cam_pitch));
    gl.glUniform3f(gl.glGetUniformLocation(s.prog_sky, "u_sky_top"), params.sky_top_r, params.sky_top_g, params.sky_top_b);
    gl.glUniform3f(gl.glGetUniformLocation(s.prog_sky, "u_sky_bot"), params.sky_bot_r, params.sky_bot_g, params.sky_bot_b);
    gl.glUniform3f(gl.glGetUniformLocation(s.prog_sky, "u_clear_col"), params.clear_r, params.clear_g, params.clear_b);
    gl.glUniform1f(gl.glGetUniformLocation(s.prog_sky, "u_has_sky"), params.sky_drawn ? 1.0f : 0.0f);

    V3d ldir = v3_norm({params.light_dx, params.light_dy, params.light_dz});
    float sx = static_cast<float>(params.cam_x + ldir.x * 120.0);
    float sy = static_cast<float>(params.cam_y + ldir.y * 120.0);
    float sz = static_cast<float>(params.cam_z + ldir.z * 120.0);
    float cx = vp.m[0]*sx + vp.m[4]*sy + vp.m[8]*sz  + vp.m[12];
    float cy = vp.m[1]*sx + vp.m[5]*sy + vp.m[9]*sz  + vp.m[13];
    float cw = vp.m[3]*sx + vp.m[7]*sy + vp.m[11]*sz + vp.m[15];
    float sun_vis = (cw > 1.0f) ? 1.0f : 0.0f;
    float suv_x = cw > 1.0f ? (cx / cw) * 0.5f + 0.5f : -10.0f;
    float suv_y = cw > 1.0f ? (cy / cw) * 0.5f + 0.5f : -10.0f;

    gl.glUniform3f(gl.glGetUniformLocation(s.prog_sky, "u_sun_dir"), static_cast<float>(ldir.x), static_cast<float>(ldir.y), static_cast<float>(ldir.z));
    gl.glUniform3f(gl.glGetUniformLocation(s.prog_sky, "u_sun_col"), params.light_r, params.light_g, params.light_b);
    gl.glUniform1f(gl.glGetUniformLocation(s.prog_sky, "u_sun_intensity"), params.light_intensity);
    gl.glUniform2f(gl.glGetUniformLocation(s.prog_sky, "u_sun_uv"), suv_x, suv_y);
    gl.glUniform1f(gl.glGetUniformLocation(s.prog_sky, "u_sun_visible"), sun_vis);

    gl.glBindVertexArray(s.quad_vao);
    gl.glDrawArrays(LX_GL_TRIANGLES, 0, 3);
  }

  // 3D Geometry pass
  gl.glEnable(LX_GL_DEPTH_TEST);
  gl.glDepthFunc(LX_GL_LESS);
  gl.glDepthMask(LX_GL_TRUE);
  gl.glPolygonMode(LX_GL_FRONT_AND_BACK, params.wireframe ? LX_GL_LINE : LX_GL_FILL);

  gl.glUseProgram(s.prog_scene);
  gl.glUniformMatrix4fv(s.u_sc_vp, 1, LX_GL_FALSE, vp.m);
  gl.glUniformMatrix4fv(s.u_sc_lvp, 1, LX_GL_FALSE, light_vp.m);
  gl.glUniform1i(s.u_sc_tex, 0);
  gl.glUniform1i(s.u_sc_smap, 1);
  gl.glActiveTexture(LX_GL_TEXTURE1);
  gl.glBindTexture(LX_GL_TEXTURE_2D, shadows_active ? s.shadow_tex : 0);

  gl.glUniform3f(s.u_sc_cam, static_cast<float>(params.cam_x), static_cast<float>(params.cam_y), static_cast<float>(params.cam_z));
  gl.glUniform1f(s.u_sc_amb_i, params.ambient_intensity);
  gl.glUniform3f(s.u_sc_amb_c, params.ambient_r, params.ambient_g, params.ambient_b);
  V3d ld = v3_norm({params.light_dx, params.light_dy, params.light_dz});
  gl.glUniform3f(s.u_sc_ldir, static_cast<float>(ld.x), static_cast<float>(ld.y), static_cast<float>(ld.z));
  gl.glUniform3f(s.u_sc_lcol, params.light_r, params.light_g, params.light_b);
  gl.glUniform1f(s.u_sc_lint, params.light_intensity);
  gl.glUniform1i(s.u_sc_sh_on, shadows_active ? 1 : 0);
  gl.glUniform1f(s.u_sc_sh_tx, shadows_active ? 1.0f / static_cast<float>(s.shadow_res) : 0.0f);

  int pcnt = std::clamp(params.point_light_count, 0, 16);
  gl.glUniform1i(s.u_sc_pt_cnt, pcnt);
  if (pcnt > 0 && params.point_lights) {
    float pr[64]{}, ci[64]{};
    for (int i = 0; i < pcnt; ++i) {
      pr[i * 4 + 0] = params.point_lights[i].x;
      pr[i * 4 + 1] = params.point_lights[i].y;
      pr[i * 4 + 2] = params.point_lights[i].z;
      pr[i * 4 + 3] = params.point_lights[i].radius;
      ci[i * 4 + 0] = params.point_lights[i].r;
      ci[i * 4 + 1] = params.point_lights[i].g;
      ci[i * 4 + 2] = params.point_lights[i].b;
      ci[i * 4 + 3] = params.point_lights[i].intensity;
    }
    gl.glUniform4fv(s.u_sc_pt_pr, pcnt, pr);
    gl.glUniform4fv(s.u_sc_pt_ci, pcnt, ci);
  }
  gl.glUniform1i(s.u_sc_fog_on, params.fog_enabled ? 1 : 0);
  gl.glUniform1f(s.u_sc_fog_s, params.fog_start);
  gl.glUniform1f(s.u_sc_fog_e, params.fog_end);
  gl.glUniform3f(s.u_sc_fog_c, params.fog_r, params.fog_g, params.fog_b);

  // Draw batched dynamic triangles
  if (!s.batch_ranges.empty()) {
    gl.glUniformMatrix4fv(s.u_sc_model, 1, LX_GL_FALSE, ident.m);
    gl.glUniformMatrix3fv(s.u_sc_nmat, 1, LX_GL_FALSE, ident_n.m);
    gl.glBindVertexArray(s.dyn_vao);
    for (const auto& br : s.batch_ranges) {
      apply_material_uniforms(s, br.mat, params.backface_cull, params.wireframe);
      gl.glDrawArrays(LX_GL_TRIANGLES, static_cast<GLint>(br.start), static_cast<GLsizei>(br.count));
    }
  }

  // Draw VRAM-cached static meshes (only a 4x4 matrix + 3x3 normal matrix uniform per mesh!)
  for (size_t i = 0; i < mesh_draw_count; ++i) {
    const auto& md = mesh_draws[i];
    auto it = s.meshes.find(md.mesh_id);
    if (it == s.meshes.end() || !it->second.vao || it->second.vert_count <= 0) continue;
    Mat4 mdl = build_model_matrix(md.tx, md.ty, md.tz, md.rx, md.ry, md.rz, md.sx, md.sy, md.sz);
    Mat3 nmat = Mat3::from_mat4_normal(mdl);
    gl.glUniformMatrix4fv(s.u_sc_model, 1, LX_GL_FALSE, mdl.m);
    gl.glUniformMatrix3fv(s.u_sc_nmat, 1, LX_GL_FALSE, nmat.m);
    apply_material_uniforms(s, md.mat, params.backface_cull, params.wireframe);
    gl.glBindVertexArray(it->second.vao);
    gl.glDrawArrays(LX_GL_TRIANGLES, 0, it->second.vert_count);
  }

  gl.glPolygonMode(LX_GL_FRONT_AND_BACK, LX_GL_FILL);
  gl.glDisable(LX_GL_CULL_FACE);

  // Depth-tested 3D lines
  if (line_count > 0 && lines) {
    s.line_verts.clear();
    s.line_verts.reserve(line_count * 12);
    for (size_t i = 0; i < line_count; ++i) {
      const auto& ln = lines[i];
      s.line_verts.push_back(ln.x0); s.line_verts.push_back(ln.y0); s.line_verts.push_back(ln.z0);
      s.line_verts.push_back(ln.r);  s.line_verts.push_back(ln.g);  s.line_verts.push_back(ln.b);
      s.line_verts.push_back(ln.x1); s.line_verts.push_back(ln.y1); s.line_verts.push_back(ln.z1);
      s.line_verts.push_back(ln.r);  s.line_verts.push_back(ln.g);  s.line_verts.push_back(ln.b);
    }
    gl.glBindBuffer(LX_GL_ARRAY_BUFFER, s.line_vbo);
    size_t bytes = s.line_verts.size() * sizeof(float);
    if (bytes > s.line_vbo_cap) {
      gl.glBufferData(LX_GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(bytes), s.line_verts.data(), LX_GL_DYNAMIC_DRAW);
      s.line_vbo_cap = bytes;
    } else {
      gl.glBufferData(LX_GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(s.line_vbo_cap), nullptr, LX_GL_DYNAMIC_DRAW);
      gl.glBufferSubData(LX_GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(bytes), s.line_verts.data());
    }
    gl.glUseProgram(s.prog_line);
    gl.glUniformMatrix4fv(gl.glGetUniformLocation(s.prog_line, "u_view_proj"), 1, LX_GL_FALSE, vp.m);
    gl.glUniform3f(gl.glGetUniformLocation(s.prog_line, "u_cam_pos"), static_cast<float>(params.cam_x), static_cast<float>(params.cam_y), static_cast<float>(params.cam_z));
    gl.glUniform1i(gl.glGetUniformLocation(s.prog_line, "u_fog_on"), params.fog_enabled ? 1 : 0);
    gl.glUniform1f(gl.glGetUniformLocation(s.prog_line, "u_fog_start"), params.fog_start);
    gl.glUniform1f(gl.glGetUniformLocation(s.prog_line, "u_fog_end"), params.fog_end);
    gl.glUniform3f(gl.glGetUniformLocation(s.prog_line, "u_fog_col"), params.fog_r, params.fog_g, params.fog_b);
    gl.glBindVertexArray(s.line_vao);
    gl.glDrawArrays(LX_GL_LINES, 0, static_cast<GLsizei>(line_count * 2));
  }

  // Resolve 4x MSAA HDR renderbuffer -> resolve_tex
  if (s.msaa_fbo) {
    gl.glBindFramebuffer(LX_GL_READ_FRAMEBUFFER, s.msaa_fbo);
    gl.glBindFramebuffer(LX_GL_DRAW_FRAMEBUFFER, s.resolve_fbo);
    gl.glBlitFramebuffer(0, 0, rw, rh, 0, 0, rw, rh, LX_GL_COLOR_BUFFER_BIT, LX_GL_NEAREST);
  }

  // ---------- PASS 2: Quarter-Res GPU Separable HDR Bloom ----------
  gl.glDisable(LX_GL_DEPTH_TEST);
  gl.glDepthMask(LX_GL_FALSE);
  gl.glBindVertexArray(s.quad_vao);
  bool bloom_active = params.bloom_enabled && params.bloom_intensity > 0.005f;
  if (bloom_active) {
    gl.glViewport(0, 0, s.bloom_w, s.bloom_h);
    // Bright-pass extract
    gl.glBindFramebuffer(LX_GL_FRAMEBUFFER, s.bloom_fbo[0]);
    gl.glUseProgram(s.prog_bloom_ext);
    gl.glActiveTexture(LX_GL_TEXTURE0);
    gl.glBindTexture(LX_GL_TEXTURE_2D, s.resolve_tex);
    gl.glUniform1i(gl.glGetUniformLocation(s.prog_bloom_ext, "u_scene"), 0);
    gl.glUniform1f(gl.glGetUniformLocation(s.prog_bloom_ext, "u_threshold"), params.bloom_threshold);
    gl.glDrawArrays(LX_GL_TRIANGLES, 0, 3);

    // Two separable 9-tap Gaussian ping-pong passes
    gl.glUseProgram(s.prog_bloom_blur);
    GLint u_src = gl.glGetUniformLocation(s.prog_bloom_blur, "u_src");
    GLint u_dir = gl.glGetUniformLocation(s.prog_bloom_blur, "u_dir");
    gl.glUniform1i(u_src, 0);
    float dx = 1.25f / static_cast<float>(s.bloom_w);
    float dy = 1.25f / static_cast<float>(s.bloom_h);
    for (int pass = 0; pass < 2; ++pass) {
      gl.glBindFramebuffer(LX_GL_FRAMEBUFFER, s.bloom_fbo[1]);
      gl.glBindTexture(LX_GL_TEXTURE_2D, s.bloom_tex[0]);
      gl.glUniform2f(u_dir, dx, 0.0f);
      gl.glDrawArrays(LX_GL_TRIANGLES, 0, 3);

      gl.glBindFramebuffer(LX_GL_FRAMEBUFFER, s.bloom_fbo[0]);
      gl.glBindTexture(LX_GL_TEXTURE_2D, s.bloom_tex[1]);
      gl.glUniform2f(u_dir, 0.0f, dy);
      gl.glDrawArrays(LX_GL_TRIANGLES, 0, 3);
    }
  }

  // ---------- PASS 3: ACES Tone Mapping + Vignette + Composite to Backbuffer ----------
  RECT cr{};
  int cw = rw, ch = rh;
  if (s.hwnd && GetClientRect(s.hwnd, &cr)) {
    cw = std::max(1, static_cast<int>(cr.right - cr.left));
    ch = std::max(1, static_cast<int>(cr.bottom - cr.top));
  }
  gl.glBindFramebuffer(LX_GL_FRAMEBUFFER, 0);
  gl.glViewport(0, 0, cw, ch);
  gl.glUseProgram(s.prog_comp);
  gl.glActiveTexture(LX_GL_TEXTURE0);
  gl.glBindTexture(LX_GL_TEXTURE_2D, s.resolve_tex);
  gl.glUniform1i(gl.glGetUniformLocation(s.prog_comp, "u_scene"), 0);
  gl.glActiveTexture(LX_GL_TEXTURE1);
  gl.glBindTexture(LX_GL_TEXTURE_2D, bloom_active ? s.bloom_tex[0] : s.resolve_tex);
  gl.glUniform1i(gl.glGetUniformLocation(s.prog_comp, "u_bloom"), 1);
  gl.glUniform1i(gl.glGetUniformLocation(s.prog_comp, "u_bloom_on"), bloom_active ? 1 : 0);
  gl.glUniform1f(gl.glGetUniformLocation(s.prog_comp, "u_bloom_int"), params.bloom_intensity);
  gl.glUniform1i(gl.glGetUniformLocation(s.prog_comp, "u_tonemap_on"), params.tonemap_enabled ? 1 : 0);
  gl.glDrawArrays(LX_GL_TRIANGLES, 0, 3);

  gl.glBindVertexArray(0);
  gl.glDepthMask(LX_GL_TRUE);
}

void clear_backbuffer(float r, float g, float b) {
  auto& s = S();
  if (!s.active) return;
  auto& gl = s.gl;
  RECT cr{};
  int cw = s.fb_w > 0 ? s.fb_w : 1, ch = s.fb_h > 0 ? s.fb_h : 1;
  if (s.hwnd && GetClientRect(s.hwnd, &cr)) {
    cw = std::max(1, static_cast<int>(cr.right - cr.left));
    ch = std::max(1, static_cast<int>(cr.bottom - cr.top));
  }
  gl.glBindFramebuffer(LX_GL_FRAMEBUFFER, 0);
  gl.glViewport(0, 0, cw, ch);
  gl.glClearColor(r, g, b, 1.0f);
  gl.glClear(LX_GL_COLOR_BUFFER_BIT);
}

void draw_hud_overlay(int width, int height, const uint8_t* rgba,
                      bool upload, int dirty_y0, int dirty_y1) {
  auto& s = S();
  if (!s.active || width <= 0 || height <= 0 || !rgba) return;
  auto& gl = s.gl;

  if (!s.hud_tex || s.hud_w != width || s.hud_h != height) {
    gl.glActiveTexture(LX_GL_TEXTURE0);
    if (!s.hud_tex) gl.glGenTextures(1, &s.hud_tex);
    gl.glBindTexture(LX_GL_TEXTURE_2D, s.hud_tex);
    gl.glPixelStorei(LX_GL_UNPACK_ALIGNMENT, 1);
    gl.glTexImage2D(LX_GL_TEXTURE_2D, 0, LX_GL_RGBA8, width, height, 0, LX_GL_RGBA, LX_GL_UNSIGNED_BYTE, rgba);
    gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_MIN_FILTER, LX_GL_NEAREST);
    gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_MAG_FILTER, LX_GL_NEAREST);
    gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_WRAP_S, LX_GL_CLAMP_TO_EDGE);
    gl.glTexParameteri(LX_GL_TEXTURE_2D, LX_GL_TEXTURE_WRAP_T, LX_GL_CLAMP_TO_EDGE);
    s.hud_w = width;
    s.hud_h = height;
  } else if (upload) {
    gl.glActiveTexture(LX_GL_TEXTURE0);
    gl.glBindTexture(LX_GL_TEXTURE_2D, s.hud_tex);
    gl.glPixelStorei(LX_GL_UNPACK_ALIGNMENT, 1);
    int y0 = std::clamp(dirty_y0, 0, height - 1);
    int y1 = std::clamp(dirty_y1, y0, height - 1);
    int rows = y1 - y0 + 1;
    const uint8_t* ptr = rgba + static_cast<size_t>(y0) * static_cast<size_t>(width) * 4;
    gl.glTexSubImage2D(LX_GL_TEXTURE_2D, 0, 0, y0, width, rows, LX_GL_RGBA, LX_GL_UNSIGNED_BYTE, ptr);
  }

  RECT cr{};
  int cw = width, ch = height;
  if (s.hwnd && GetClientRect(s.hwnd, &cr)) {
    cw = std::max(1, static_cast<int>(cr.right - cr.left));
    ch = std::max(1, static_cast<int>(cr.bottom - cr.top));
  }
  gl.glBindFramebuffer(LX_GL_FRAMEBUFFER, 0);
  gl.glViewport(0, 0, cw, ch);
  gl.glDisable(LX_GL_DEPTH_TEST);
  gl.glDepthMask(LX_GL_FALSE);
  gl.glEnable(LX_GL_BLEND);
  gl.glBlendFunc(LX_GL_SRC_ALPHA, LX_GL_ONE_MINUS_SRC_ALPHA);
  gl.glUseProgram(s.prog_hud);
  gl.glActiveTexture(LX_GL_TEXTURE0);
  gl.glBindTexture(LX_GL_TEXTURE_2D, s.hud_tex);
  gl.glUniform1i(gl.glGetUniformLocation(s.prog_hud, "u_hud"), 0);
  gl.glBindVertexArray(s.quad_vao);
  gl.glDrawArrays(LX_GL_TRIANGLES, 0, 3);
  gl.glBindVertexArray(0);
  gl.glDisable(LX_GL_BLEND);
  gl.glDepthMask(LX_GL_TRUE);
}

void present(void* native_hwnd, int target_fps) {
  auto& s = S();
  if (!s.active) return;
  (void)target_fps;
  HDC hdc = s.hdc;
  if (!hdc && native_hwnd) hdc = GetDC(static_cast<HWND>(native_hwnd));
  if (hdc) {
    SwapBuffers(hdc);
  }
}

bool readback_rgb(int width, int height, uint8_t* out_rgb) {
  auto& s = S();
  if (!s.active || width <= 0 || height <= 0 || !out_rgb) return false;
  int rw = width, rh = height;
  RECT cr{};
  if (s.hwnd && GetClientRect(s.hwnd, &cr)) {
    int cw = static_cast<int>(cr.right - cr.left);
    int ch = static_cast<int>(cr.bottom - cr.top);
    if (cw > 0 && ch > 0) {
      rw = std::min(width, cw);
      rh = std::min(height, ch);
    }
  }
  auto& gl = s.gl;
  gl.glBindFramebuffer(LX_GL_FRAMEBUFFER, 0);
  gl.glPixelStorei(LX_GL_PACK_ALIGNMENT, 1);
  if (rw != width || rh != height) {
    std::memset(out_rgb, 0, static_cast<size_t>(width) * static_cast<size_t>(height) * 3);
  }
  std::vector<uint8_t> tmp(static_cast<size_t>(rw) * static_cast<size_t>(rh) * 3);
  gl.glReadPixels(0, 0, rw, rh, LX_GL_RGB, LX_GL_UNSIGNED_BYTE, tmp.data());
  // Flip vertically from OpenGL bottom-left origin to Lityx top-left origin
  const size_t src_row = static_cast<size_t>(rw) * 3;
  const size_t dst_row = static_cast<size_t>(width) * 3;
  for (int y = 0; y < rh; ++y) {
    std::memcpy(out_rgb + static_cast<size_t>(y) * dst_row,
                tmp.data() + static_cast<size_t>(rh - 1 - y) * src_row,
                src_row);
  }
  return true;
}

void on_resize(int width, int height) {
  auto& s = S();
  if (!s.active) return;
  RECT cr{};
  if (s.hwnd && GetClientRect(s.hwnd, &cr)) {
    int cw = std::max(1, static_cast<int>(cr.right - cr.left));
    int ch = std::max(1, static_cast<int>(cr.bottom - cr.top));
    s.gl.glViewport(0, 0, cw, ch);
  } else if (width > 0 && height > 0) {
    s.gl.glViewport(0, 0, width, height);
  }
}

} // namespace lityx_gl

#else // Non-Windows: clean no-op stub (uses headless software rasterizer)

namespace lityx_gl {
bool init(void*, int, int) { return false; }
void shutdown() {}
bool is_active() { return false; }
const char* renderer_info() { return "Software Rasterizer (Linux/Headless)"; }
bool upload_texture(int64_t, int, int, const uint8_t*, uint64_t) { return false; }
void delete_texture(int64_t) {}
bool upload_mesh(int64_t, const GpuVertex*, size_t, uint64_t) { return false; }
void delete_mesh(int64_t) {}
void render_3d_frame(const GpuFrameParams&, const GpuTri*, size_t,
                     const GpuMeshDraw*, size_t, const GpuLine*, size_t) {}
void clear_backbuffer(float, float, float) {}
void draw_hud_overlay(int, int, const uint8_t*, bool, int, int) {}
void present(void*, int) {}
bool readback_rgb(int, int, uint8_t*) { return false; }
void on_resize(int, int) {}
} // namespace lityx_gl

#endif
