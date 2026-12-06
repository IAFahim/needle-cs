using System.Collections.Generic;
using UnityEngine;

namespace Needle.Samples
{
    [AddComponentMenu("Needle/Samples/Order Panel")]
    public sealed class OrderPanel : MonoBehaviour
    {
        [Tooltip("The Needle Agent that receives orders and reports what it did.")]
        public NeedleAgentComponent Agent;

        [TextArea(2, 6)]
        public string Hint = "Try “move to 120, 45” or “give Lyra 3 potions”.";

        readonly List<string> log = new List<string>();
        string order = string.Empty;
        Vector2 scroll;

        void OnEnable()
        {
            if (Agent == null)
            {
                Debug.LogError("[Needle] Assign a Needle Agent to the Order Panel.", this);
                return;
            }
            Agent.Answered += OnAnswered;
            Agent.OnUnsure.AddListener(Say);
            Agent.OnReply.AddListener(Say);
            Agent.OnFailed.AddListener(Fail);
        }

        void OnDisable()
        {
            if (Agent == null) return;
            Agent.Answered -= OnAnswered;
            Agent.OnUnsure.RemoveListener(Say);
            Agent.OnReply.RemoveListener(Say);
            Agent.OnFailed.RemoveListener(Fail);
        }

        void OnAnswered(NeedleAgentResult result)
        {
            if (result.Kind == AnswerKind.Calls)
                foreach (NeedleAgentCall call in result.Calls)
                    Add("→ " + call);
            Add("   (" + result.Milliseconds.ToString("0") + " ms, confidence " + result.Confidence.ToString("0.00") + ")");
        }

        void Say(string line) => Add("“" + line + "”");

        void Fail(string reason) => Add(reason);

        void Add(string line)
        {
            log.Add(line);
            if (log.Count > 200) log.RemoveAt(0);
            scroll.y = float.MaxValue;
        }

        void OnGUI()
        {
            GUILayout.BeginArea(new Rect(10, 10, Mathf.Min(Screen.width - 20, 640), Screen.height - 20), GUI.skin.box);
            GUILayout.Label(Agent == null ? "Assign a Needle Agent" : Agent.LoadError ??
                (!Agent.isActiveAndEnabled ? "Disabled" : !Agent.IsReady ? "Loading…" : Agent.IsBusy ? "Thinking…" : "Ready"));
            GUILayout.Label(Hint);
            GUILayout.BeginHorizontal();
            GUI.SetNextControlName("order");
            order = GUILayout.TextField(order);
            bool send = GUILayout.Button("Ask", GUILayout.Width(60))
                || (Event.current.type == EventType.KeyDown && Event.current.keyCode == KeyCode.Return && GUI.GetNameOfFocusedControl() == "order");
            GUILayout.EndHorizontal();
            if (send && Agent != null && !string.IsNullOrWhiteSpace(order))
            {
                Add("> " + order);
                Agent.Ask(order);
                order = string.Empty;
            }
            scroll = GUILayout.BeginScrollView(scroll);
            foreach (string line in log) GUILayout.Label(line);
            GUILayout.EndScrollView();
            GUILayout.EndArea();
        }
    }
}
