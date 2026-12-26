using System;
using System.Reflection;
using System.Text.RegularExpressions;
using Xunit;

namespace Needle.Tests;

public sealed class EnglishG2PPlainWordTests
{
    [Fact]
    public void PlainWordShortcutIsAnExactFullRegexMatch()
    {
        var method = typeof(EnglishG2P).GetMethod("PlainAsciiWord", BindingFlags.NonPublic | BindingFlags.Static);
        Assert.NotNull(method);
        var accept = (Func<string, bool>)method!.CreateDelegate(typeof(Func<string, bool>));
        var field = typeof(EnglishG2P).GetField("Subtoken", BindingFlags.NonPublic | BindingFlags.Static);
        var regex = Assert.IsType<Regex>(field!.GetValue(null));
        void Check(string text, bool expected)
        {
            Assert.Equal(expected, accept(text));
            if (!expected) return;
            var match = Assert.Single(regex.Matches(text));
            Assert.Equal(0, match.Index);
            Assert.Equal(text, match.Value);
        }
        for (char first = 'A'; first <= 'z'; first++)
        {
            bool letter = first is >= 'A' and <= 'Z' or >= 'a' and <= 'z';
            Check(first.ToString(), letter);
            for (char second = ' '; second <= '~'; second++)
                Check(new string(new[] { first, second }), letter && second is >= 'a' and <= 'z');
        }
        var random = new Random(6211);
        for (int i = 0; i < 2048; i++)
        {
            var word = new char[random.Next(3, 64)];
            for (int j = 0; j < word.Length; j++) word[j] = (char)('a' + random.Next(26));
            if ((i & 1) == 0) word[0] = char.ToUpperInvariant(word[0]);
            Check(new string(word), true);
            word[random.Next(1, word.Length)] = 'X';
            Check(new string(word), false);
        }
        foreach (var text in new[] { "", "NASA", "camelCase", "Élan", "a\u0301", "a’b", "a-b", "a2b", "a\t", "a中", "a\U0001F600" })
            Check(text, false);
    }
}
