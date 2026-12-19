#!/bin/bash
set -eu
C="${WINDDESK_CROSS_DIR:-$(cd "$(dirname "$0")/../../../../runs/winddesk15/cross" && pwd)}"
WV2="${WEBVIEW2_LIB:-$(find "$C/cargo/registry/src" -path "*/webview2-com-sys-*/x64/WebView2Loader.dll.lib" | head -1)}"
out=""; objs=(); libs=(); subsystem="console"
while (($#)); do
 a="$1"; shift
 case "$a" in
  -o) out="$1"; shift;;
  -Wl,--subsystem,windows) subsystem="windows";;
  -Wl,--gc-sections|-Wl,-O1|-Wl,--strip-all|-Wl,--dynamicbase|-Wl,--disable-auto-image-base|-Wl,--high-entropy-va|-Wl,--nxcompat) ;;
  -Wl,-Bstatic|-Wl,-Bdynamic|-fno-use-linker-plugin|-m64|-no-pie|-nodefaultlibs) ;;
  -Wl,*) ;;
  -l:libpthread.a) ;;
  -lgcc|-lgcc_eh|-lmingwex|-lmsvcrt|-lmingw32) ;;
  -lWebView2Loader.dll|-lWebView2Loader) libs+=("$WV2");;
  -lkernel32|-lntdll|-luserenv|-lws2_32|-ldbghelp|-luser32) libs+=("$C/winlibs/${a#-l}.lib");;
  -l*) ;;
  *.o|*.obj|*.rlib) objs+=("$a");;
  *) ;;
 esac
done
args=(/nologo /machine:x64 "/subsystem:$subsystem" /force:multiple /opt:ref /opt:icf "/out:$out" /lldmingw /alternatename:__image_base__=__ImageBase)
for a in "${objs[@]}"; do args+=("$a"); done
args+=("$C/winlibs/crt2.obj" "$C/winlibs/mingw32.lib" "$C/winlibs/unwind.lib")
for f in "$C"/winlibs/api-ms-win-crt-*.lib; do args+=("$f"); done
for l in "${libs[@]}"; do args+=("$l"); done
for f in "$C"/winlibs/*.lib; do
 case "$f" in *kernel32*|*ntdll*|*userenv*|*ws2_32*|*dbghelp*|*user32*|*mingw32*|*api-ms-win-crt*|*shell32*|*advapi32*|*unwind*) ;; *) args+=("$f");; esac
done
exec /usr/bin/lld-link "${args[@]}"
