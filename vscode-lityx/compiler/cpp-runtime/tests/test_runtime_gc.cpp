#include "lityx_gc.hpp"
#include "lityx_runtime.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <thread>

int main() {
  lx_rt_init();

  // 1. Math primitives & extensions
  assert(lx_math_add(2, 2) == 4);
  assert(lx_math_sub(10, 3) == 7);
  assert(lx_math_mul(6, 7) == 42);
  assert(lx_math_div(20, 4) == 5);
  assert(lx_math_mod(17, 5) == 2);
  assert(lx_math_abs(-99) == 99);
  assert(lx_math_clamp(150, 0, 100) == 100);
  assert(lx_math_clamp(-5, 0, 100) == 0);
  assert(lx_math_sqrt(16.0) == 4.0);
  assert(lx_math_hypot(3.0, 4.0) == 5.0);
  assert(lx_math_round(3.6) == 4.0);

  // 2. Random & Time
  lx_random_seed(42);
  int64_t r1 = lx_random_int(10, 20);
  assert(r1 >= 10 && r1 <= 20);
  LxString* uuid = lx_random_uuid();
  assert(lx_str_len(uuid) == 36);
  assert(lx_time_unix() > 1700000000);
  assert(lx_str_len(lx_time_iso()) == 20);

  // 3. OS & Hardware info
  assert(lx_os_cpu_count() >= 1);
  assert(lx_str_len(lx_os_name()) > 0);
  assert(lx_str_len(lx_os_arch()) > 0);
  assert(lx_os_pid() > 0);
  assert(lx_os_mkdir(lx_str_from_cstr("/tmp/lityx_rt_dir")) == 1);
  assert(lx_os_is_dir(lx_str_from_cstr("/tmp/lityx_rt_dir")) == 1);

  // 4. JSON & Map / Dyn GC
  LxString* raw_json = lx_str_from_cstr("{\"engine\":\"Lityx\",\"ver\":2,\"tags\":[\"fast\",\"gc\"]}");
  assert(lx_json_valid(raw_json) == 1);
  LxDyn* parsed = lx_json_parse(raw_json);
  void* root_parsed = parsed;
  lx_gc_push_root(&root_parsed);

  LxDyn* eng = lx_dyn_index_str(parsed, lx_str_from_cstr("engine"));
  assert(std::strcmp(lx_dyn_to_str(eng)->data, "Lityx") == 0);
  assert(lx_dyn_to_i64(lx_dyn_index_str(parsed, lx_str_from_cstr("ver"))) == 2);
  LxDyn* tags = lx_dyn_index_str(parsed, lx_str_from_cstr("tags"));
  assert(std::strcmp(lx_dyn_to_str(lx_dyn_index_int(tags, 1))->data, "gc") == 0);

  LxString* serialized = lx_json_stringify_dyn(parsed);
  assert(lx_str_contains(serialized, lx_str_from_cstr("\"engine\":\"Lityx\"")) == 1);

  // 5. Real local loopback HTTP test (serve_once + http_get)
  std::thread srv([]() {
    lx_http_serve_once(19876, 200, lx_str_from_cstr("{\"pong\":true}"),
                       lx_str_from_cstr("application/json"));
  });
  lx_time_sleep(40);
  LxMap* http_res = lx_http_get(lx_str_from_cstr("http://127.0.0.1:19876/ping"));
  assert(lx_dyn_to_i64(lx_map_get(http_res, lx_str_from_cstr("status"))) == 200);
  assert(lx_dyn_to_bool(lx_map_get(http_res, lx_str_from_cstr("ok"))) == 1);
  assert(std::strcmp(lx_dyn_to_str(lx_map_get(http_res, lx_str_from_cstr("body")))->data,
                     "{\"pong\":true}") == 0);
  srv.join();

  // 6. ligame 2D Engine headless render + collision + BMP screenshot
  lx_ligame_set_headless(1);
  assert(lx_ligame_init(lx_str_from_cstr("Lityx 2D Test"), 128, 96) == 1);
  lx_ligame_clear(10, 12, 18);
  lx_ligame_rect(10, 10, 32, 32, 56, 189, 248);
  lx_ligame_circle(80, 48, 16, 250, 204, 21);
  lx_ligame_text(8, 80, lx_str_from_cstr("SCORE 100"), 255, 255, 255);
  lx_ligame_present();
  assert(lx_ligame_frame_count() == 1);
  assert(lx_ligame_collide_rect(10, 10, 20, 20, 25, 25, 20, 20) == 1);
  assert(lx_ligame_collide_rect(0, 0, 10, 10, 50, 50, 10, 10) == 0);
  assert(lx_ligame_save_frame(lx_str_from_cstr("/tmp/lityx_frame.bmp")) == 1);
  assert(lx_os_file_size(lx_str_from_cstr("/tmp/lityx_frame.bmp")) > 1000);
  lx_ligame_close();

  // 7. Crypto & Path
  assert(std::strcmp(lx_crypto_sha256(lx_str_from_cstr("abc"))->data,
                     "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0);
  LxString* b64 = lx_crypto_b64_encode(lx_str_from_cstr("Lityx!"));
  assert(std::strcmp(lx_crypto_b64_decode(b64)->data, "Lityx!") == 0);

  // 8. Mark-and-Sweep GC root cleanup
  lx_gc_pop_roots(1);
  lx_gc_collect();
  assert(lx_gc_live_count() == 0);
  assert(lx_gc_bytes() == 0);

  lx_rt_shutdown();
  std::printf("ALL LITYX C++ GC, JSON, HTTP, LIGAME 2D & STDLIB TESTS PASSED!\n");
  return 0;
}
