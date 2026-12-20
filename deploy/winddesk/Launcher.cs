using System;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Collections.Generic;

[assembly: AssemblyTitle("风序 WindDesk")]
[assembly: AssemblyVersion("1.0.0.0")]
class Launcher {
    [DllImport("kernel32.dll", CharSet=CharSet.Unicode, SetLastError=true)]
    static extern IntPtr LoadLibraryEx(string path, IntPtr file, uint flags);
    [DllImport("kernel32.dll", ExactSpelling=true)]
    static extern IntPtr GetProcAddress(IntPtr lib,string name);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    delegate int PyMain(int count, IntPtr argv);
    static readonly Assembly app=Assembly.GetExecutingAssembly();
    static string Hash(Stream s) {
        using(var h=SHA256.Create()) return BitConverter.ToString(h.ComputeHash(s)).Replace("-","").ToLowerInvariant();
    }
    static string Prepare() {
        var home=Environment.GetEnvironmentVariable("LOCALAPPDATA");
        if(String.IsNullOrWhiteSpace(home)) throw new IOException("找不到 LOCALAPPDATA");
        string root;
        using(var s=app.GetManifestResourceStream("manifest"))
            root=Path.Combine(home,"WindDesk-Atlas","runtime-"+Hash(s).Substring(0,16));
        Directory.CreateDirectory(root);
        using(var guard=File.Open(Path.Combine(root,".prepare"),FileMode.OpenOrCreate,FileAccess.Write,FileShare.None))
        using(var reader=new StreamReader(app.GetManifestResourceStream("manifest")))
        using(var payload=new ZipArchive(app.GetManifestResourceStream("payload"),ZipArchiveMode.Read)){
            foreach(var entry in payload.Entries) {
                var dest=Path.GetFullPath(Path.Combine(root,entry.FullName));
                if(!dest.StartsWith(root+"\\",StringComparison.OrdinalIgnoreCase)) throw new InvalidDataException();
                var expected=reader.ReadLine();
                if(File.Exists(dest)) using(var s=File.OpenRead(dest)) if(Hash(s)==expected) continue;
                Directory.CreateDirectory(Path.GetDirectoryName(dest));
                string temp=dest+".part";
                using(var s=entry.Open())
                using(var f=File.Create(temp)) {
                    s.CopyTo(f); f.Position=0;
                    if(Hash(f)!=expected) throw new InvalidDataException(entry.FullName);
                }
                if(File.Exists(dest)) File.Replace(temp,dest,null);
                else File.Move(temp,dest);
            }
        }
        return root;
    }
    static int Main(string[] args) {
        Console.OutputEncoding=new UTF8Encoding(false);
        try {
            Console.Error.WriteLine("风序 · 正在校验本机运行环境，首次启动请稍候…");
            string root=Prepare();
            Environment.CurrentDirectory=root;
            Environment.SetEnvironmentVariable("PATH",root+";"+Path.Combine(root,"DLLs")+";"+Environment.SystemDirectory+";"+Environment.GetEnvironmentVariable("SystemRoot"));
            IntPtr lib=LoadLibraryEx(Path.Combine(root,"python314.dll"),IntPtr.Zero,8);
            if(lib==IntPtr.Zero) throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error());
            var run=(PyMain)Marshal.GetDelegateForFunctionPointer(GetProcAddress(lib,"Py_Main"),typeof(PyMain));
            var list=new List<string>{app.Location,"-I","-B","-u","-X","utf8",Path.Combine(root,"server.py")};
            list.AddRange(args);
            IntPtr argv=Marshal.AllocHGlobal((list.Count+1)*IntPtr.Size);
            for(int i=0;i<list.Count;i++) Marshal.WriteIntPtr(argv,i*IntPtr.Size,Marshal.StringToHGlobalUni(list[i]));
            Marshal.WriteIntPtr(argv,list.Count*IntPtr.Size,IntPtr.Zero);
            int code=run(list.Count,argv);
            if(code==0) return 0;
        } catch(Exception e) { Console.Error.WriteLine(e.Message); }
        if(Array.IndexOf(args,"--no-browser")<0 && !Console.IsInputRedirected){
            Console.Error.WriteLine("启动未完成，请检查是否已启动、磁盘空间和工作区。按回车退出。");
            Console.ReadLine();
        }
        return 1;
    }
}
