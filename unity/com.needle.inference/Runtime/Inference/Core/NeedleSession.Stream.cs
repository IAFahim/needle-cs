using System;

namespace Needle;

public sealed unsafe partial class NeedleSession
{
    byte[]? provisionalInput;
    byte[]? provisionalOutput;
    byte[]? provisionalRaw;
    CallSpan[]? provisionalSpans;
    RepairScratch? provisionalScratch;

    internal bool TurnRunning => turn.Phase is not (TurnPhase.Idle or TurnPhase.Done);

    internal bool TurnEnded => turn.Phase == TurnPhase.Done;

    internal Reply TurnResult => turn.Result;

    internal int TurnWork => turn.PromptFed + turn.Progress.DecodeTokens;

    internal int TurnReasoningLength => turn.Progress.ReasoningLength;

    internal int TurnResponseLength => turn.Progress.ResponseLength;

    internal ReadOnlySpan<byte> TurnCallText => turn.CallsReady ? new ReadOnlySpan<byte>(callText, 0, callTextLength) : default;

    internal byte[] CallTextBuffer => callText;

    internal ToolSet ToolSet => allTools;

    internal ThreadPolicy Threading => options.ResolvedThreading;

    internal bool TryFindToolAlias(ReadOnlySpan<byte> alias, out int tool) => allTools.Aliases.TryFindTool(alias, out tool);

    internal bool BeginStreamed(ReadOnlySpan<byte> input, bool toolResult) => BeginTurn(input, toolResult, typed: false);

    internal bool StepStreamed(Span<byte> calls, Span<byte> reasoning, Span<byte> response) => StepTurn(calls, reasoning, response);

    internal void AbandonTurn()
    {
        if (TurnRunning) End(Abandon(ReplyStatus.Cancelled, FailureReason.None, turn.Progress));
    }

    internal void EnsureStreamBuffers()
    {
        if (provisionalInput != null) return;
        provisionalInput = new byte[callText.Length + 1];
        provisionalOutput = new byte[restored.Length];
        provisionalRaw = new byte[restored.Length];
        provisionalSpans = new CallSpan[callSpans.Length];
        if (repairPlan != null) provisionalScratch = new RepairScratch(callSpans.Length, Math.Max(64, callSpans.Length * 4), restored.Length + repairPlan.LongestValue * 8);
    }

    internal bool TryProvisionalCall(int closeEnd, out int tool, out ReadOnlySpan<byte> arguments, out bool withheld, out bool ungrounded)
    {
        EnsureStreamBuffers();
        tool = -1;
        arguments = default;
        withheld = false;
        ungrounded = false;
        if (!turn.CallsReady || closeEnd <= 0 || closeEnd > callTextLength) return false;
        var input = provisionalInput!;
        var output = provisionalOutput!;
        var spans = provisionalSpans!;
        new ReadOnlySpan<byte>(callText, 0, closeEnd).CopyTo(input);
        input[closeEnd] = (byte)']';
        if (!CallRestorer.TryRestore(allTools.Aliases, new ReadOnlySpan<byte>(input, 0, closeEnd + 1), output, keyScratch, spans, out var required, out var count)) return false;
        if (count == 0 || required > output.Length) return false;
        var last = count - 1;
        var raw = spans[last];
        tool = raw.Tool;
        new ReadOnlySpan<byte>(output, raw.ArgumentsStart, raw.ArgumentsLength).CopyTo(provisionalRaw);
        arguments = new ReadOnlySpan<byte>(provisionalRaw, 0, raw.ArgumentsLength);
        if (repairPlan == null) return true;
        var outcome = ArgumentRepair.Apply(repairPlan, provisionalScratch!, repairRequest!, repairHistory!, repairToday, output, required, spans, ref count, out var repaired);
        ungrounded = (outcome & RepairOutcome.Ungrounded) != 0;
        var rewritten = (outcome & (RepairOutcome.Repaired | RepairOutcome.Negated | RepairOutcome.Invalid | RepairOutcome.Duplicate)) != 0 && repaired <= output.Length;
        if (!rewritten) return true;
        if (provisionalScratch!.Calls[last].Removed)
        {
            withheld = true;
            return true;
        }
        if (count == 0) return true;
        var kept = spans[count - 1];
        tool = kept.Tool;
        arguments = new ReadOnlySpan<byte>(output, kept.ArgumentsStart, kept.ArgumentsLength);
        return true;
    }
}
