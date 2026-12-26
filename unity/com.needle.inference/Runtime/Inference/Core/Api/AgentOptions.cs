namespace Needle;

public enum Toggle : byte
{
    Default,
    On,
    Off,
}

public struct AgentOptions
{
    public const int NoReasoning = -1;

    public const float UpstreamFloor = 0.1f;

    public int Threads { get; set; }

    public ThreadPolicy? Threading { get; set; }

    public FrameBudget FrameBudget { get; set; }

    public int Context { get; set; }

    public int ReasoningBudget { get; set; }

    public int MaxCallTokens { get; set; }

    public float RefuseBelow { get; set; }

    public Toggle AutoDate { get; set; }

    public Toggle Repair { get; set; }

    public bool Stateless { get; set; }

    public int RetrievalTopK { get; set; }

    public Toggle JumpForward { get; set; }

    public Toggle PromptLookup { get; set; }

    internal readonly NeedleOptions ToNeedleOptions(string? system) => new()
    {
        Threads = Threads <= 0 ? 0 : Threads,
        Threading = Threading,
        FrameBudget = FrameBudget,
        Context = Context > 0 ? Context : 2048,
        ReasoningBudget = ReasoningBudget == 0 ? 96 : ReasoningBudget < 0 ? 0 : ReasoningBudget,
        MaxCallTokens = MaxCallTokens > 0 ? MaxCallTokens : 384,
        System = system,
        AutoDate = AutoDate != Toggle.Off,
        RefuseBelow = RefuseBelow == 0 ? UpstreamFloor : RefuseBelow < 0 ? 0f : RefuseBelow,
        RetrievalTopK = RetrievalTopK > 0 ? RetrievalTopK : int.MaxValue,
        JumpForward = JumpForward == Toggle.On,
        PromptLookup = PromptLookup == Toggle.On,
        Stateless = Stateless,
        Repair = Repair != Toggle.Off,
    };
}
