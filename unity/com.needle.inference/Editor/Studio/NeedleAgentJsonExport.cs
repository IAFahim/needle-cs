using Studio.Authoring;

namespace Needle.EditorTools
{
    public sealed class NeedleAgentJsonExport : IJsonExport
    {
        public string Id => "com.needle.inference";
        public string DisplayName => "Needle Agent";
        public bool CanExport => NeedleAgentExport.CanExport;
        public void Write(string directory) => NeedleAgentExport.Write(directory);
    }
}
