using System;

namespace Needle;

[AttributeUsage(AttributeTargets.Interface, AllowMultiple = false, Inherited = false)]
public sealed class ToolsAttribute : Attribute
{
}

[AttributeUsage(AttributeTargets.Parameter, AllowMultiple = false, Inherited = false)]
public sealed class ArgAttribute : Attribute
{
    public double Min { get; set; } = double.NaN;

    public double Max { get; set; } = double.NaN;

    public int MaxLength { get; set; }

    public bool Inferred { get; set; }
}

[AttributeUsage(AttributeTargets.Interface, AllowMultiple = false, Inherited = false)]
public sealed class ToolSchemaAttribute : Attribute
{
    public ToolSchemaAttribute(string json) => Json = json;

    public string Json { get; }
}

public interface IToolArgs<TSelf> where TSelf : struct, IToolArgs<TSelf>
{
    string ToolName { get; }

    bool TryRead(Call call, out TSelf args);
}

internal static class ToolCatalog<TTools> where TTools : class
{
    public static readonly string Json = Find();

    static string Find()
    {
        var type = typeof(TTools);
        foreach (var attribute in type.GetCustomAttributes(typeof(ToolSchemaAttribute), false))
            return ((ToolSchemaAttribute)attribute).Json;
        throw new InvalidOperationException($"{type.Name} has no generated tool schema; declare it as a partial interface marked [Tools] and reference the Needle generator");
    }
}
