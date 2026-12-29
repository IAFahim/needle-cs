using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace Needle;

internal static class NumberWords
{
    static readonly string[] Ones =
    {
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    };

    static readonly string[] Tens = { "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety" };

    static readonly string[] Scales =
    {
        "", "thousand", "million", "billion", "trillion", "quadrillion", "quintillion", "sextillion",
        "septillion", "octillion", "nonillion", "decillion",
    };

    public static string Cardinal(decimal value)
    {
        var text = new StringBuilder();
        if (value < 0)
        {
            text.Append("minus ");
            value = -value;
        }
        AppendCardinal(text, decimal.Truncate(value));
        return text.ToString();
    }

    static void AppendCardinal(StringBuilder text, decimal value)
    {
        if (value < 20)
        {
            text.Append(Ones[(int)value]);
            return;
        }
        if (value < 100)
        {
            var v = (int)value;
            text.Append(Tens[v / 10]);
            if (v % 10 != 0) text.Append('-').Append(Ones[v % 10]);
            return;
        }
        if (value < 1000)
        {
            var v = (int)value;
            text.Append(Ones[v / 100]).Append(" hundred");
            if (v % 100 != 0)
            {
                text.Append(" and ");
                AppendCardinal(text, v % 100);
            }
            return;
        }
        var groups = new List<int>();
        var rest = value;
        while (rest > 0)
        {
            groups.Add((int)(rest % 1000));
            rest = decimal.Truncate(rest / 1000);
        }
        if (groups.Count > Scales.Length) throw new OverflowException("number too large to read out");
        var first = true;
        for (var i = groups.Count - 1; i >= 0; i--)
        {
            var g = groups[i];
            if (g == 0) continue;
            if (!first) text.Append(i == 0 && g < 100 ? " and " : ", ");
            AppendCardinal(text, g);
            if (i > 0) text.Append(' ').Append(Scales[i]);
            first = false;
        }
    }

    public static string Ordinal(decimal value)
    {
        var cardinal = Cardinal(value);
        var cut = cardinal.LastIndexOfAny(new[] { ' ', '-' });
        var head = cut < 0 ? "" : cardinal.Substring(0, cut + 1);
        var last = cut < 0 ? cardinal : cardinal.Substring(cut + 1);
        last = last switch
        {
            "one" => "first",
            "two" => "second",
            "three" => "third",
            "five" => "fifth",
            "eight" => "eighth",
            "nine" => "ninth",
            "twelve" => "twelfth",
            _ when last.EndsWith("y", StringComparison.Ordinal) => last.Substring(0, last.Length - 1) + "ieth",
            _ => last + "th",
        };
        return head + last;
    }

    public static string Year(decimal value)
    {
        var suffix = "";
        if (value < 0)
        {
            value = -value;
            suffix = " BC";
        }
        var high = decimal.Truncate(value / 100);
        var low = (int)(value % 100);
        string text;
        if (high == 0 || (high % 10 == 0 && low < 10) || high >= 100) text = Cardinal(value);
        else
        {
            var lowText = low == 0 ? "hundred" : low < 10 ? "oh-" + Cardinal(low) : Cardinal(low);
            text = Cardinal(high) + " " + lowText;
        }
        return text + suffix;
    }

    public static string Decimal(string digits)
    {
        var dot = digits.IndexOf('.');
        var negative = digits.StartsWith("-", StringComparison.Ordinal);
        var whole = digits.Substring(negative ? 1 : 0, dot - (negative ? 1 : 0));
        var fraction = digits.Substring(dot + 1).TrimEnd('0');
        var text = new StringBuilder();
        if (negative) text.Append("minus ");
        AppendCardinal(text, whole.Length == 0 ? 0 : decimal.Parse(whole, CultureInfo.InvariantCulture));
        if (fraction.Length == 0) return text.ToString();
        text.Append(" point");
        foreach (var c in fraction) text.Append(' ').Append(Ones[c - '0']);
        return text.ToString();
    }
}
