using System;
using System.Collections.Generic;
using System.Text;

namespace Needle;

internal sealed class AliasTable
{
    readonly byte[][] toolAliases;
    readonly byte[][] toolOriginalsEscaped;
    readonly string[] toolOriginals;
    readonly byte[][][] propertyAliases;
    readonly byte[][][] propertyOriginalsEscaped;
    readonly int[][][] opaquePaths;

    internal const int NoPathKey = -1;
    internal const int ArrayItem = -2;

    public int LongestPropertyAlias { get; }

    public AliasTable(IReadOnlyDictionary<string, string> toolNames, IReadOnlyDictionary<string, Dictionary<string, string>> properties, IReadOnlyList<JsonValue> tools)
    {
        var count = toolNames.Count;
        toolAliases = new byte[count][];
        toolOriginalsEscaped = new byte[count][];
        toolOriginals = new string[count];
        propertyAliases = new byte[count][][];
        propertyOriginalsEscaped = new byte[count][][];
        opaquePaths = new int[count][][];
        var path = new List<int>();
        var literals = new List<int[]>();
        var tool = 0;
        foreach (var pair in toolNames)
        {
            toolAliases[tool] = Encoding.UTF8.GetBytes(pair.Key);
            toolOriginalsEscaped[tool] = EscapedUtf8(pair.Value);
            toolOriginals[tool] = pair.Value;
            var map = properties[pair.Key];
            propertyAliases[tool] = new byte[map.Count][];
            propertyOriginalsEscaped[tool] = new byte[map.Count][];
            var property = 0;
            foreach (var entry in map)
            {
                propertyAliases[tool][property] = EscapedUtf8(entry.Key);
                propertyOriginalsEscaped[tool][property] = EscapedUtf8(entry.Value);
                LongestPropertyAlias = Math.Max(LongestPropertyAlias, propertyAliases[tool][property].Length);
                property++;
            }
            var normalized = tools[tool];
            if (normalized.GetString("name") != pair.Key)
                foreach (var candidate in tools)
                    if (candidate.GetString("name") == pair.Key) { normalized = candidate; break; }
            literals.Clear();
            CollectLiteralPaths(normalized.Get("parameters"), map, path, literals, forceObject: true);
            opaquePaths[tool] = literals.Count == 0 ? Array.Empty<int[]>() : literals.ToArray();
            tool++;
        }
    }

    internal bool HasLiteralPaths(int tool) => opaquePaths[tool].Length != 0;

    internal bool IsOpaquePath(int tool, ReadOnlySpan<int> path)
    {
        foreach (var literal in opaquePaths[tool])
            if (path.SequenceEqual(literal)) return true;
        return false;
    }

    static int PropertyIndex(Dictionary<string, string> properties, string alias)
    {
        var index = 0;
        foreach (var pair in properties)
        {
            if (pair.Key == alias) return index;
            index++;
        }
        return NoPathKey;
    }

    static bool TryLiteral(JsonValue schema, out bool composite)
    {
        composite = false;
        if (schema.Kind != JsonKind.Object) return false;
        if (schema.Get("enum") is { Kind: JsonKind.Array } options && options.Items.Count > 0)
        {
            foreach (var value in options.Items)
                composite |= value.Kind is JsonKind.Object or JsonKind.Array;
            return true;
        }
        if (schema.Get("const") is { } constant)
        {
            composite = constant.Kind is JsonKind.Object or JsonKind.Array;
            return true;
        }
        return false;
    }

    static void CollectLiteralPaths(JsonValue? schema, Dictionary<string, string> properties, List<int> path, List<int[]> literals, bool forceObject = false)
    {
        if (schema == null || schema.Kind != JsonKind.Object) return;
        if (!forceObject)
        {
            if (TryLiteral(schema, out var composite))
            {
                if (composite) literals.Add(path.ToArray());
                return;
            }
            var branches = schema.Get("anyOf") ?? schema.Get("oneOf");
            if (branches is { Kind: JsonKind.Array } && branches.Items.Count is > 0 and <= 16)
            {
                var anyComposite = false;
                foreach (var branch in branches.Items)
                {
                    if (!TryLiteral(branch, out var branchComposite)) return;
                    anyComposite |= branchComposite;
                }
                if (anyComposite) literals.Add(path.ToArray());
                return;
            }
        }

        var objectSchema = forceObject;
        var arraySchema = false;
        if (!forceObject)
        {
            var type = schema.Get("type");
            if (type is { Kind: JsonKind.Array })
            {
                foreach (var value in type.Items)
                {
                    objectSchema |= value.Text == "object";
                    arraySchema |= value.Text == "array";
                }
            }
            else if (type is { Kind: JsonKind.String })
            {
                objectSchema = type.Text == "object";
                arraySchema = type.Text == "array";
            }
            else
            {
                objectSchema = schema.Get("properties") != null;
                arraySchema = !objectSchema && schema.Get("items") != null;
            }
        }

        if (objectSchema && schema.Get("properties") is { Kind: JsonKind.Object } members)
            foreach (var property in members.Members)
            {
                var index = PropertyIndex(properties, property.Key);
                if (index == NoPathKey) continue;
                path.Add(index);
                CollectLiteralPaths(property.Value, properties, path, literals);
                path.RemoveAt(path.Count - 1);
            }
        if (arraySchema && schema.Get("items") is { } items)
        {
            path.Add(ArrayItem);
            CollectLiteralPaths(items, properties, path, literals);
            path.RemoveAt(path.Count - 1);
        }
    }

    public string OriginalTool(int tool) => toolOriginals[tool];

    public ReadOnlySpan<byte> ToolAlias(int tool) => toolAliases[tool];

    public ReadOnlySpan<byte> OriginalToolEscaped(int tool) => toolOriginalsEscaped[tool];

    public bool TryFindTool(ReadOnlySpan<byte> alias, out int tool)
    {
        for (tool = 0; tool < toolAliases.Length; tool++)
            if (alias.SequenceEqual(toolAliases[tool])) return true;
        return false;
    }

    public bool TryFindProperty(int tool, ReadOnlySpan<byte> aliasEscaped, out ReadOnlySpan<byte> originalEscaped) =>
        TryFindProperty(tool, aliasEscaped, out originalEscaped, out _);

    internal int PropertyIndex(int tool, ReadOnlySpan<byte> aliasEscaped)
    {
        var aliases = propertyAliases[tool];
        for (var property = 0; property < aliases.Length; property++)
            if (aliasEscaped.SequenceEqual(aliases[property])) return property;
        return NoPathKey;
    }

    internal bool TryFindProperty(int tool, ReadOnlySpan<byte> aliasEscaped, out ReadOnlySpan<byte> originalEscaped, out int property)
    {
        property = PropertyIndex(tool, aliasEscaped);
        if (property != NoPathKey)
        {
            originalEscaped = propertyOriginalsEscaped[tool][property];
            return true;
        }
        originalEscaped = default;
        return false;
    }

    static byte[] EscapedUtf8(string text)
    {
        var builder = new StringBuilder();
        JsonValue.WriteString(builder, text);
        return Encoding.UTF8.GetBytes(builder.ToString(1, builder.Length - 2));
    }
}
