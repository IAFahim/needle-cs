using System;
using System.Diagnostics;

namespace Needle
{

    public sealed class NeedleAgentCall
    {

        public string Tool { get; internal set; }

        public string Arguments { get; internal set; }

        public override string ToString() => Tool + "(" + Arguments + ")";
    }

    public sealed class NeedleAgentResult
    {

        public string Order { get; internal set; }

        public AnswerKind Kind { get; internal set; }

        public AnswerWhy Why { get; internal set; }

        public float Confidence { get; internal set; }

        public string Text { get; internal set; }

        public NeedleAgentCall[] Calls { get; internal set; }

        public double Milliseconds { get; internal set; }

        public bool Ok => Kind == AnswerKind.Calls || Kind == AnswerKind.Text;

        internal static NeedleAgentResult Copy(string order, Answer answer, string[] toolNames)
        {
            var calls = answer.Calls;
            var copied = calls.IsEmpty ? Array.Empty<NeedleAgentCall>() : new NeedleAgentCall[calls.Count];
            for (int i = 0; i < calls.Count; i++)
            {
                var call = calls[i];
                copied[i] = new NeedleAgentCall { Tool = toolNames[call.Tool], Arguments = call.Arguments.ToString() };
            }

            return new NeedleAgentResult
            {
                Order = order,
                Kind = answer.Kind,
                Why = answer.Why,
                Confidence = answer.Confidence,
                Text = answer.Kind == AnswerKind.Text ? answer.Text.ToString() : string.Empty,
                Calls = copied,
                Milliseconds = answer.Details.ElapsedTicks * 1000.0 / Stopwatch.Frequency
            };
        }

        public override string ToString()
        {
            if (Kind == AnswerKind.Calls) return string.Join<NeedleAgentCall>(", ", Calls);
            if (Kind == AnswerKind.Text) return Text;
            return Kind + (Why == AnswerWhy.None ? string.Empty : " (" + Why + ")");
        }
    }
}
