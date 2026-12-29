using UnityEngine;

namespace Needle
{

    [CreateAssetMenu(menuName = "Needle/Agent", fileName = "Agent", order = 102)]
    public sealed class NeedleAgentAsset : ScriptableObject
    {
        [Tooltip("The model this agent runs.")]
        public NeedleModelAsset Model;

        [Tooltip("The actions this agent can take.")]
        public NeedleToolSet Tools;

        [Tooltip("Facts the agent always knows, one per line, for example who it is, where it is, or who the player is.")]
        [TextArea(3, 10)]
        public string Persona = string.Empty;

        [Header("Behaviour")]
        [Tooltip("Minimum confidence for an action. Lower scores trigger On Unsure. Set to 0 to disable the confidence floor.")]
        [Range(0f, 1f)]
        public float RefuseBelow = 0.3f;

        [Tooltip("What the agent says when it is unsure or cannot help.")]
        public string UnsureLine = "Sorry, I didn't catch that.";

        [Tooltip("Remember earlier orders, so \"do that again\" or \"him too\" work. Leave off to handle each order independently.")]
        public bool Remember;

        [Tooltip("Allow extra reasoning before acting. This gives the model more time for complex orders.")]
        public bool Think = true;

        [Tooltip("Add today's date and time to what the agent knows.")]
        public bool KnowsTheDate;

        [Header("Performance")]
        [Tooltip("CPU threads available to the agent while it answers. Higher values can speed up replies and leave fewer threads for the game.")]
        [Range(1, 8)]
        public int Threads = 2;

        [Tooltip("With many tools, show the model only the best matching ones. 0 shows every tool.")]
        [Min(0)]
        public int OnlyBestTools;

        [Tooltip("Warm up the inference kernels while loading. Turn off to reduce loading time.")]
        public bool WarmUp = true;

        public AgentOptions ToOptions()
        {
            return new AgentOptions
            {
                Threading = ThreadPolicy.Game.WithThreads(Mathf.Max(1, Threads)),
                RefuseBelow = RefuseBelow <= 0f ? -1f : RefuseBelow,
                Stateless = !Remember,
                ReasoningBudget = Think ? 0 : AgentOptions.NoReasoning,
                AutoDate = KnowsTheDate ? Toggle.On : Toggle.Off,
                RetrievalTopK = OnlyBestTools,
            };
        }
    }
}
