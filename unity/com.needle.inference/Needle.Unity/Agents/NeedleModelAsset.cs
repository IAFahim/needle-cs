using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;

namespace Needle
{
    [CreateAssetMenu(menuName = "Needle/Model", fileName = "Needle Model", order = 100)]
    public sealed class NeedleModelAsset : ScriptableObject
    {
        [Tooltip("File name in Assets/StreamingAssets, for example needle3.cact.")]
        public string FileName = "needle3.cact";

        [Tooltip("Read the model's pages during loading so the first order does not have to wait for disk.")]
        public bool Prefault = true;

        [Min(-1)]
        [Tooltip("Expected size in bytes of the Android copy. Use -1 to accept any size.")]
        public long ExpectedBytes = -1;

        readonly Dictionary<(string Path, bool Prefault), SharedModel> models =
            new Dictionary<(string, bool), SharedModel>();

        public IEnumerator Prepare(Action<string> onReady, Action<string> onError)
        {
            var fileName = FileName;
            if (string.IsNullOrWhiteSpace(fileName))
            {
                onError("Enter a StreamingAssets file name on the Needle Model asset, such as needle3.cact.");
                yield break;
            }

            var streaming = ModelLoader.StreamingPath(fileName);
            if (!ModelLoader.IsApkUrl(streaming))
            {
                onReady(streaming);
                yield break;
            }

            var cached = ModelLoader.CachedPath(fileName);
            yield return ModelLoader.OpenAsync(fileName, model =>
            {
                model.Dispose();
                onReady(cached);
            }, onError, cache: true, prefault: false, expectedBytes: ExpectedBytes);
        }

        internal NeedleModel Acquire(string path, bool prefault)
        {
            lock (models)
            {
                var key = (path, prefault);
                if (!models.TryGetValue(key, out var shared))
                {
                    shared = new SharedModel(NeedleModel.Open(path, prefault));
                    models.Add(key, shared);
                }
                shared.Users++;
                return shared.Model;
            }
        }

        internal void Release(string path, bool prefault)
        {
            lock (models)
            {
                var key = (path, prefault);
                var shared = models[key];
                if (--shared.Users == 0)
                {
                    models.Remove(key);
                    shared.Model.Dispose();
                }
            }
        }

        sealed class SharedModel
        {
            public readonly NeedleModel Model;
            public int Users;

            public SharedModel(NeedleModel model) => Model = model;
        }
    }
}
