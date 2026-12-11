using System;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Windows.Forms;

internal static class Installer
{
    [STAThread]
    private static int Main(string[] args)
    {
        bool extractOnly = args.Length == 2 && args[0] == "--extract-to";
        try
        {
            AppContext.SetSwitch("Switch.System.IO.UseLegacyPathHandling", false);
            AppContext.SetSwitch("Switch.System.IO.BlockLongPaths", false);
            Assembly assembly = Assembly.GetExecutingAssembly();
            string version = assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>().InformationalVersion;
            string install = extractOnly ? Path.GetFullPath(args[1]) : Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Silver Extract", version);
            if (!Directory.Exists(install))
                Extract(assembly, install);
            else if (extractOnly)
                throw new IOException("Extraction destination already exists.");
            if (extractOnly) return 0;

            string python = Path.Combine(install, "runtime", "python", "pythonw.exe");
            string script = Path.Combine(install, "main.py");
            Type shellType = Type.GetTypeFromProgID("WScript.Shell", true);
            dynamic shell = Activator.CreateInstance(shellType);
            string programs = Environment.GetFolderPath(Environment.SpecialFolder.Programs);
            dynamic shortcut = shell.CreateShortcut(Path.Combine(programs, "Silver Extract " + version + ".lnk"));
            shortcut.TargetPath = python;
            shortcut.Arguments = "-E -s \"" + script + "\"";
            shortcut.WorkingDirectory = install;
            shortcut.Save();
            System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo {
                FileName = python, Arguments = shortcut.Arguments, WorkingDirectory = install, UseShellExecute = false
            });
            return 0;
        }
        catch (Exception error)
        {
            if (extractOnly) Console.Error.WriteLine(error);
            else MessageBox.Show(error.Message, "Silver Extract Setup", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }

    private static void Extract(Assembly assembly, string install)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(install));
        string staging = Path.Combine(Path.GetDirectoryName(install), ".silver-" + Guid.NewGuid().ToString("N").Substring(0, 12));
        Directory.CreateDirectory(staging);
        try
        {
            using (Stream payload = assembly.GetManifestResourceStream("SilverPayload"))
            using (ZipArchive zip = new ZipArchive(payload, ZipArchiveMode.Read))
                zip.ExtractToDirectory(staging);
            Directory.Move(staging, install);
        }
        finally
        {
            if (Directory.Exists(staging)) Directory.Delete(staging, true);
        }
    }
}
