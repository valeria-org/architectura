/* Native main-thread C-slot TBC oracle, linked to official Lua 5.4.8. */
#include "lua.h"
#include "lauxlib.h"
#include "lualib.h"
#include <stdio.h>
static int record(lua_State *L) {
  int n = lua_gettop(L);
  fputs("__EVENT__", stdout);
  for (int i = 1; i <= n; ++i) {
    if (i != 1) putchar(':');
    switch (lua_type(L,i)) {
      case LUA_TNIL: fputs("nil", stdout); break;
      case LUA_TBOOLEAN: fputs(lua_toboolean(L,i) ? "true" : "false", stdout); break;
      case LUA_TTABLE:
        lua_getfield(L,i,"id");fputs("table:",stdout);
        fputs(lua_tostring(L,-1),stdout);lua_pop(L,1);break;
      default: fputs(lua_tostring(L,i),stdout);break;
    }
  }
  putchar('\n');fflush(stdout);return 0;
}
int main(int argc, char **argv) {
  if (argc != 3) return 2;
  lua_State *L = luaL_newstate();
  luaL_openlibs(L);
  lua_pushcfunction(L,record);lua_setglobal(L,"record");
  if (luaL_dostring(L,"collectgarbage('stop');warn('@on');attach=setmetatable;"
      "collect=function() collectgarbage('collect') end;throw=function(v) error(v,0) end")) return 3;
  if (luaL_loadfile(L,argv[1])) return 4;
  lua_pushstring(L,argv[2]);
  if (lua_pcall(L,1,3,0)) return 5;
  lua_toclose(L,1);lua_toclose(L,3);
  lua_close(L);
  puts("__CLOSED__");return 0;
}
