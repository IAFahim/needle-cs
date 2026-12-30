using System;
using System.Text;
using Xunit;

namespace Needle.Tests;

public sealed class GroundingGateTests
{
    const string Tools = """
[{"name":"set_timer","parameters":{"type":"object","properties":{"time_human":{"type":"string","minLength":1}},"required":["time_human"]}},
 {"name":"create_reminder","parameters":{"type":"object","properties":{"message":{"type":"string"},"date_time_human":{"type":"string","description":"The user's date or time phrase copied word for word."}},"required":["message","date_time_human"]}},
 {"name":"reply_to_notification","parameters":{"type":"object","properties":{"notification_match":{"type":"string","enum":["Maya","Leo","Dr. Patel","Cactus Team"]},"text":{"type":"string"}},"required":["notification_match","text"]}},
 {"name":"dismiss_notification","parameters":{"type":"object","properties":{"notification_match":{"type":"string","enum":["Maya","Leo","Dr. Patel","Cactus Team"]}},"required":["notification_match"]}},
 {"name":"set_cooking_timer","parameters":{"type":"object","properties":{"label":{"type":"string","description":"Label for the timer, copied from the user."},"minutes":{"type":"integer","minimum":1}},"required":["label","minutes"]}},
 {"name":"log_meal","parameters":{"type":"object","properties":{"description":{"type":"string"},"meal_type":{"type":"string","enum":["breakfast","lunch","dinner","snack"]}},"required":["description"]}},
 {"name":"log_contact","parameters":{"type":"object","properties":{"email":{"type":"string","format":"email"}},"required":["email"]}},
 {"name":"set_focus_timer","parameters":{"type":"object","properties":{"label":{"type":"string"},"minutes":{"type":"integer","minimum":1}},"required":["minutes"]}},
 {"name":"set_default_timer","parameters":{"type":"object","properties":{"label":{"type":"string","default":"Focus"},"minutes":{"type":"integer","minimum":1}},"required":["minutes"]}}]
""";

    static (string Json, RepairOutcome Outcome, string Ungrounded) Run(string query, string generated, string system = "", string? earlier = null, string tools = Tools)
    {
        var set = new ToolSet(tools);
        var plan = new RepairPlan(set, tools);
        var scratch = new RepairScratch(16, 64, 4096);
        var request = new RepairText(1024);
        var history = new RepairText(8192);
        history.Load(Encoding.UTF8.GetBytes(system));
        if (earlier is not null) history.Append(Encoding.UTF8.GetBytes(earlier));
        var q = Encoding.UTF8.GetBytes(query);
        request.Load(q);
        history.Append(q);
        var buffer = new byte[4096];
        var spans = new CallSpan[16];
        Assert.True(CallRestorer.TryRestore(set.Aliases, Encoding.UTF8.GetBytes(generated), buffer, new byte[64], spans, out var length, out var count));
        var outcome = ArgumentRepair.Apply(plan, scratch, request, history, new DateTime(2026, 11, 27), buffer, length, spans, ref count, out var required);
        return (Encoding.UTF8.GetString(buffer, 0, required), outcome, Encoding.UTF8.GetString(scratch.Ungrounded, 0, scratch.UngroundedLength).Trim());
    }

    static string Call(string name, string args) => $$"""[{"name":"{{name}}","arguments":{{args}}}]""";

    [Fact]
    public void FreeTextTheRequestNeverSaysIsUngrounded()
    {
        var (_, outcome, ungrounded) = Run("set a timer for negative 5 minutes", Call("set_timer", """{"time_human":"05 minutes"}"""));
        Assert.True(outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.Equal("set_timer.time_human", ungrounded);
        Assert.True(Run("set a timer for negative 5 minutes", Call("set_timer", """{"time_human":"5 minutes"}""")).Outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.True(Run("set a cooking timer for minus 5 minutes for the rice", Call("set_cooking_timer", """{"label":"rice","minutes":5}""")).Outcome.HasFlag(RepairOutcome.Ungrounded));
    }

    [Fact]
    public void FreeTextCopiedFromTheRequestIsGrounded()
    {
        Assert.False(Run("start a timer for 25 minutes", Call("set_timer", """{"time_human":"25 minutes"}""")).Outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.False(Run("set a timer that goes off at 9:15 pm", Call("set_timer", """{"time_human":"9:15pm"}""")).Outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.False(Run("set an alarm for seven in the morning", Call("set_timer", """{"time_human":"7:00 AM"}""")).Outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.False(Run("wake me at seven pm", Call("set_timer", """{"time_human":"19:00"}""")).Outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.False(Run("timer until noon", Call("set_timer", """{"time_human":"12:00 pm"}""")).Outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.True(Run("set a timer for 5 minutes", Call("set_timer", """{"time_human":"8 minutes"}""")).Outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.False(Run("log jane.doe@example.com", Call("log_contact", """{"email":"jane.doe@example.com"}""")).Outcome.HasFlag(RepairOutcome.Ungrounded));
    }

    [Fact]
    public void HumanPhraseIsNotResolvedToADateAndAnInventedDateIsUngrounded()
    {
        var generated = Call("create_reminder", """{"message":"submit the timesheet","date_time_human":"2026-11-28 16:00"}""");
        var (json, outcome, ungrounded) = Run("remind me yesterday at 4pm to submit the timesheet", generated, "date: 2026-11-27 Fri 09:30");
        Assert.Contains("2026-11-28 16:00", json);
        Assert.True(outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.Equal("create_reminder.date_time_human", ungrounded);
        var kept = Run("remind me tomorrow at 7am to call mom", Call("create_reminder", """{"message":"call mom","date_time_human":"tomorrow at 7am"}"""), "date: 2026-11-27 Fri 09:30");
        Assert.Contains("tomorrow at 7am", kept.Json);
        Assert.False(kept.Outcome.HasFlag(RepairOutcome.Ungrounded));
    }

    [Fact]
    public void NameTheRequestNeverSaysIsUngrounded()
    {
        var (_, outcome, ungrounded) = Run("reply to Priya saying happy birthday", Call("reply_to_notification", """{"notification_match":"Maya","text":"happy birthday"}"""));
        Assert.True(outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.Equal("reply_to_notification.notification_match", ungrounded);
        Assert.False(Run("reply to Dr. Patel saying see you then", Call("reply_to_notification", """{"notification_match":"Dr. Patel","text":"see you then"}""")).Outcome.HasFlag(RepairOutcome.Ungrounded));
    }

    [Fact]
    public void NeverBeforeATitledNameNegatesTheCall()
    {
        var (json, outcome, _) = Run("never dismiss notifications from Dr. Patel", Call("dismiss_notification", """{"notification_match":"Dr. Patel"}"""));
        Assert.Equal("[]", json);
        Assert.True(outcome.HasFlag(RepairOutcome.Negated));
    }

    [Fact]
    public void TheSystemTextDoesNotStateANumber()
    {
        const string system = "date: 2026-11-27 Fri 02:11; Map each explicit action to exactly one declared call.";
        var (_, outcome, ungrounded) = Run("set a cooking timer for the rice", Call("set_cooking_timer", """{"label":"rice","minutes":1}"""), system);
        Assert.True(outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.Equal("set_cooking_timer.minutes", ungrounded);
        Assert.True(Run("set a cooking timer for the rice", Call("set_cooking_timer", """{"label":"rice","minutes":11}"""), system).Outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.False(Run("set a rice timer for one minute", Call("set_cooking_timer", """{"label":"rice","minutes":1}"""), system).Outcome.HasFlag(RepairOutcome.Ungrounded));
    }

    [Fact]
    public void ALabelThatOnlyRestatesTheToolIsUngrounded()
    {
        var (_, outcome, ungrounded) = Run("start a timer for 25 minutes", Call("set_cooking_timer", """{"label":"timer","minutes":25}"""));
        Assert.True(outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.Equal("set_cooking_timer.label", ungrounded);
        Assert.False(Run("start a pasta timer for 9 minutes", Call("set_cooking_timer", """{"label":"pasta","minutes":9}""")).Outcome.HasFlag(RepairOutcome.Ungrounded));
    }

    [Fact]
    public void RequiredFreeTextCannotBeFilledFromSystemInstructions()
    {
        const string system = "date: 2026-12-10 Thu 12:00; Map each explicit supported appliance action to exactly one declared call; never duplicate an action. Do not guess missing values. Unsupported, invalid, ambiguous, and negated requests return no call.";
        const string query = "start a timer for 25 minutes";
        var generated = Call("set_cooking_timer", """{"label":"Appliance","minutes":25}""");
        var (_, outcome, ungrounded) = Run(query, generated, system);
        Assert.True(outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.Equal("set_cooking_timer.label", ungrounded);
        Assert.False(Run("start an Appliance timer for 25 minutes", generated, system).Outcome.HasFlag(RepairOutcome.Ungrounded));
        var named = Call("set_cooking_timer", """{"label":"Morning Tea","minutes":25}""");
        Assert.False(Run(query, named, system, "My breakfast timer is named Morning Tea.").Outcome.HasFlag(RepairOutcome.Ungrounded));
    }

    [Fact]
    public void JoinedFreeTextMustAlsoComeFromATurn()
    {
        var generated = Call("set_cooking_timer", """{"label":"DeepWork","minutes":25}""");
        Assert.True(Run("start a timer for 25 minutes", generated, "Tools support deep work plans.").Outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.False(Run("start a Deep Work timer for 25 minutes", generated).Outcome.HasFlag(RepairOutcome.Ungrounded));
    }

    [Fact]
    public void OptionalAndDefaultFreeTextRemainValid()
    {
        const string system = "The focus timer supports an optional label.";
        var absent = Run("start a timer for 25 minutes", Call("set_focus_timer", """{"minutes":25}"""), system);
        Assert.False(absent.Outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.DoesNotContain("label", absent.Json);
        var named = Run("start a Study timer for 25 minutes", Call("set_focus_timer", """{"label":"Study","minutes":25}"""), system);
        Assert.False(named.Outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.Contains("\"label\":\"Study\"", named.Json);
        var defaults = Run("start a timer for 25 minutes", Call("set_default_timer", """{"label":"Focus","minutes":25}"""));
        Assert.False(defaults.Outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.DoesNotContain("label", defaults.Json);
    }

    [Theory]
    [InlineData("Copy from the user.")]
    [InlineData("  Name for the report, COPIED FROM THE USER.  ")]
    public void ExactCopyMarkerRequiresRecordedInputInsteadOfSystemWords(string description)
    {
        var tools = $$$"""[{"name":"write_report","parameters":{"type":"object","properties":{"name":{"type":"string","description":"{{{description}}}"}}, "required":["name"]}}]""";
        var call = Call("write_report", """{"name":"Mango"}""");
        const string system = "The profile default is Mango.";
        Assert.Equal("write_report.name", Run("write the report", call, system, tools: tools).Ungrounded);
        Assert.Equal("", Run("write the report called Mango", call, system, tools: tools).Ungrounded);
    }

    [Theory]
    [InlineData("Color for the status notification. If caller says no color, use the system profile default.")]
    [InlineData("The default need not be copied from the user. Use the system profile default.")]
    [InlineData("When a color is provided, copy from the user; otherwise use the system profile default.")]
    [InlineData("If caller specifies a color, copy from the user, otherwise use the system profile default.")]
    [InlineData("Use the player’s color, copied from the user, when supplied. Otherwise use the system profile default.")]
    [InlineData("Never, unless consent was given, copy from the user. Use the system profile default.")]
    [InlineData("Never for the signal, copied from the user.")]
    [InlineData("Not for the signal, copied from the user.")]
    [InlineData("No for the signal, copied from the user.")]
    public void TrustedSystemDefaultRemainsGroundedWithoutAnExplicitUserCopyRequirement(string description)
    {
        var tools = $$$"""[{"name":"set_status","parameters":{"type":"object","properties":{"color":{"type":"string","description":"{{{description}}}"}}, "required":["color"]}}]""";
        const string system = "Output colors are Mango, Rose and Iris. Use Mango as the default color for a status signal.";
        var grounded = Run("set status", Call("set_status", """{"color":"Mango"}"""), system, tools: tools);
        Assert.Equal("", grounded.Ungrounded);
        Assert.False(grounded.Outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.Contains("\"color\":\"Mango\"", grounded.Json);
        var unknown = Run("set status", Call("set_status", """{"color":"Indigo"}"""), system, tools: tools);
        Assert.True(unknown.Outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.Equal("set_status.color", unknown.Ungrounded);
    }

    [Fact]
    public void APieceOfAnEarlierCallsTextIsADuplicate()
    {
        var generated = """[{"name":"log_meal","arguments":{"description":"turkey sandwich on rye","meal_type":"lunch"}},{"name":"log_meal","arguments":{"description":"rye","meal_type":"lunch"}}]""";
        var (json, outcome, _) = Run("log lunch, turkey sandwich on rye", generated);
        Assert.Equal("""[{"name":"log_meal","arguments":{"description":"turkey sandwich on rye","meal_type":"lunch"}}]""", json);
        Assert.True(outcome.HasFlag(RepairOutcome.Duplicate));
        var both = """[{"name":"log_meal","arguments":{"description":"oat milk","meal_type":"snack"}},{"name":"log_meal","arguments":{"description":"milk","meal_type":"snack"}}]""";
        Assert.Contains("\"milk\"", Run("log a snack of oat milk and milk", both).Json);
    }

    [Fact]
    public void VerbatimNegativeCopiedTextRemainsGrounded()
    {
        var generated = Call("reply_to_notification", """{"notification_match":"Maya","text":"temperature -3"}""");
        var (json, outcome, ungrounded) = Run("reply to Maya saying temperature -3", generated);
        Assert.Equal(generated, json);
        Assert.False(outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.Equal("", ungrounded);
    }

    [Fact]
    public void CopiedTextCannotDropAnExplicitLiteralMinus()
    {
        var generated = Call("reply_to_notification", """{"notification_match":"Maya","text":"temperature 3"}""");
        var (json, outcome, ungrounded) = Run("reply to Maya saying temperature -3", generated);
        Assert.Equal(generated, json);
        Assert.True(outcome.HasFlag(RepairOutcome.Ungrounded));
        Assert.Equal("reply_to_notification.text", ungrounded);
    }

    [Theory]
    [InlineData("reply to Maya saying temperature minus twenty five", "temperature -25", "")]
    [InlineData("reply to Maya saying temperature minus twenty five", "temperature 25", "reply_to_notification.text")]
    [InlineData("reply to Maya saying temperature minus twenty five", "temperature minus twenty five", "")]
    [InlineData("reply to Maya saying temperature twenty five", "temperature 25", "")]
    public void SpokenCompoundCopiedTextPreservesItsNumericSign(string query, string value, string expectedUngrounded)
    {
        var generated = Call("reply_to_notification", $$"""{"notification_match":"Maya","text":"{{value}}"}""");
        var (json, outcome, ungrounded) = Run(query, generated);
        Assert.Equal(generated, json);
        Assert.Equal(expectedUngrounded, ungrounded);
        Assert.Equal(expectedUngrounded.Length != 0, outcome.HasFlag(RepairOutcome.Ungrounded));
    }
}
