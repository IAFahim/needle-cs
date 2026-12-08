using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Reflection.Emit;
using System.Threading;
using Xunit;

namespace Needle.Tests;

public sealed class StartupWakeChannelTests
{
    [Fact]
    public void RegistersArmsAndExercisesTheRealWakeBeforeStartingTheWorker()
    {
        var start = typeof(NeedleHost).GetMethod("StartCore", BindingFlags.Instance | BindingFlags.NonPublic)!;
        var body = ReadBody(start, out var jumps);
        var lifecycle = body.Select((instruction, index) => (instruction, index))
            .Where(x => x.instruction.Method is { } method && (
                (method.DeclaringType == typeof(NeedleHost) && method.Name == "WakeTrampoline" && x.instruction.Op == OpCodes.Ldftn) ||
                (method.DeclaringType == typeof(NeedleChannel) && method.Name is "SetWake" or "SetSleeping" or "Wake") ||
                (method.DeclaringType == typeof(Thread) && method.Name is ".ctor" or "Start"))).ToArray();

        Assert.Equal(
            ["WakeTrampoline", "SetWake", "SetSleeping=1", "Wake", "SetSleeping=0", ".ctor", "Start"],
            lifecycle.Select(x => x.instruction.Method!.Name is "SetSleeping" ? $"SetSleeping={ArgumentValue(x.index)}" : x.instruction.Method!.Name));
        var first = lifecycle[0].instruction.Offset;
        var worker = lifecycle[^1].instruction.Offset;
        Assert.DoesNotContain(jumps, jump => jump.From < first && jump.To > first && jump.To <= worker);
        Assert.DoesNotContain(body.Skip(lifecycle[0].index).Take(lifecycle[^1].index - lifecycle[0].index),
            x => x.Op.FlowControl is FlowControl.Branch or FlowControl.Cond_Branch or FlowControl.Return or FlowControl.Throw);

        long? ArgumentValue(int index)
        {
            var value = body[index - 1];
            if (value.Op == OpCodes.Conv_I8) value = body[index - 2];
            return value.Op == OpCodes.Ldc_I4_0 ? 0 : value.Op == OpCodes.Ldc_I4_1 ? 1 :
                value.Op == OpCodes.Ldc_I8 || value.Op == OpCodes.Ldc_I4 || value.Op == OpCodes.Ldc_I4_S ? value.Operand : null;
        }
    }

    [Fact]
    public unsafe void WakeCallsTheRegisteredTargetOnlyWhileArmed()
    {
        var channel = NeedleChannel.Allocate(1, 1);
        try
        {
            var calls = 0;
            channel.SetWake(&RecordWake, &calls);
            channel.Wake();
            Assert.Equal(0, calls);
            channel.SetSleeping(1);
            channel.Wake();
            Assert.Equal(1, calls);
            channel.SetSleeping(0);
            channel.Wake();
            Assert.Equal(1, calls);
            Assert.False(channel.HasPendingRequest);
            Assert.False(channel.HasCompletedReply);
        }
        finally
        {
            channel.Free();
        }
    }

    static unsafe void RecordWake(void* state) => ++*(int*)state;

    readonly record struct Instruction(int Offset, OpCode Op, long Operand, MethodBase? Method);

    static Instruction[] ReadBody(MethodBase method, out List<(int From, int To)> jumps)
    {
        jumps = [];
        var opcodes = typeof(OpCodes).GetFields(BindingFlags.Public | BindingFlags.Static)
            .Select(field => (OpCode)field.GetValue(null)!).ToDictionary(op => (ushort)op.Value);
        var code = method.GetMethodBody()!.GetILAsByteArray()!;
        var instructions = new List<Instruction>();
        for (var at = 0; at < code.Length;)
        {
            var offset = at;
            var key = (ushort)code[at++];
            if (key == 0xfe) key = (ushort)(0xfe00 | code[at++]);
            var op = opcodes[key];
            var remaining = code.AsSpan(at);
            var size = op.OperandType switch
            {
                OperandType.InlineNone => 0,
                OperandType.ShortInlineBrTarget or OperandType.ShortInlineI or OperandType.ShortInlineVar => 1,
                OperandType.InlineVar => 2,
                OperandType.InlineI8 or OperandType.InlineR => 8,
                OperandType.InlineSwitch => 4 + 4 * BinaryPrimitives.ReadInt32LittleEndian(remaining),
                _ => 4
            };
            var operand = size == 8 ? BinaryPrimitives.ReadInt64LittleEndian(remaining) :
                size >= 4 ? BinaryPrimitives.ReadInt32LittleEndian(remaining) : size == 1 ? (sbyte)remaining[0] : 0;
            var called = op.OperandType == OperandType.InlineMethod ? method.Module.ResolveMethod((int)operand) : null;
            if (op.OperandType is OperandType.ShortInlineBrTarget or OperandType.InlineBrTarget)
                jumps.Add((offset, at + size + (int)operand));
            if (op.OperandType == OperandType.InlineSwitch)
                for (var i = 4; i < size; i += 4)
                    jumps.Add((offset, at + size + BinaryPrimitives.ReadInt32LittleEndian(remaining[i..])));
            instructions.Add(new Instruction(offset, op, operand, called));
            at += size;
        }
        return instructions.ToArray();
    }
}
