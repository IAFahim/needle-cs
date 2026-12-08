using System;
using System.IO;
using Needle;

using var model = Model.Open(args[0]);
using var engine = new Engine(model, 12);
engine.Feed([1, 42, 266, 17]);
var ids = new int[8];
for (var i = 0; i < ids.Length; i++)
{
    ids[i] = engine.Greedy();
    if (i + 1 < ids.Length) engine.Feed(ids.AsSpan(i, 1));
}
Console.WriteLine(string.Join(",", ids));
var tools = File.ReadAllText(args[1]);
string[] queries = ["what's it like in Lagos right now?", "set a timer for 12 minutes and play some Miles Davis"];
for (var i = 0; i < 3; i++)
{
    using var session = new NeedleSession(model, tools, new NeedleOptions { MaxCallTokens = i == 1 ? 256 : 512 });
    var result = session.Complete(queries[i % 2]);
    if (!result.Success || result.DecodeTokens < 1 || result.FunctionCalls.Count == 0) return 1;
    Console.WriteLine(result.ToJson());
}
return 0;
