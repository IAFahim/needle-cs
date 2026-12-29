using System;
using System.Threading;

namespace Needle
{
    internal sealed class AgentWorker : IDisposable
    {
        readonly NeedleModelAsset model;
        readonly string path;
        readonly bool prefault;
        readonly object gate = new object();

        NeedleAgent agent;
        bool disposed;
        volatile bool ready;
        volatile string loadError;

        public AgentWorker(NeedleModelAsset model, string path, bool prefault, string toolsJson,
            AgentOptions options, string persona, bool warmUp)
        {
            this.model = model;
            this.path = path;
            this.prefault = prefault;
            var loader = new Thread(() => Load(toolsJson, options, persona, warmUp))
            {
                IsBackground = true,
                Name = "Needle agent loader"
            };
            loader.Start();
        }

        public bool IsReady => ready;
        public string LoadError => loadError;

        public bool TryPost(string order) => agent.TryPost(order);
        public bool TryTake(out Answer answer) => agent.TryTake(out answer);
        public void Cancel() => agent.Cancel();

        void Load(string toolsJson, AgentOptions options, string persona, bool warmUp)
        {
            NeedleAgent loaded = default;
            bool acquired = false;
            try
            {
                var weights = model.Acquire(path, prefault);
                acquired = true;
                loaded = weights.Agent(toolsJson, options);
                if (!string.IsNullOrWhiteSpace(persona)) loaded.SetSystem(persona);
                if (warmUp) loaded.WarmUp();
                loaded.Post(string.Empty);
                loaded.Take();

                lock (gate)
                {
                    if (!disposed)
                    {
                        agent = loaded;
                        ready = true;
                        return;
                    }
                }
            }
            catch (Exception error)
            {
                loadError = $"Could not start the agent with model '{path}'. {error.Message}";
            }

            try { loaded.Dispose(); }
            finally { if (acquired) model.Release(path, prefault); }
        }

        public void Dispose()
        {
            lock (gate)
            {
                if (disposed) return;
                disposed = true;
                if (!ready) return;
                ready = false;
            }

            try { agent.Dispose(); }
            finally { model.Release(path, prefault); }
        }
    }
}
