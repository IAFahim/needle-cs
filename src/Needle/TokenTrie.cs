using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;

namespace Needle;

internal sealed unsafe class TokenTrie : IDisposable
{
    const int MaxTokenBytes = 64;

    readonly int vocab;
    readonly int maskWords;
    int* edgeStart;
    int* edgeCount;
    byte* edgeByte;
    int* edgeNode;
    int* tokenHead;
    int* tokenNext;
    uint* safeMask;
    int* special;
    int specialCount;
    readonly byte** specialBytes;
    readonly int* specialLength;
    byte* pool;
    const int MaskCacheSlots = 64;
    readonly bool shared;
    Workspace workspace;

    readonly struct Workspace
    {
        public readonly GrammarState* WalkStates;
        public readonly nuint* Programs;
        public readonly long* Serials;
        public readonly ulong* Hashes;
        public readonly int* Depths;
        public readonly ulong* Frames;
        public readonly uint* Masks;

        public Workspace(int words) : this()
        {
            try
            {
                WalkStates = (GrammarState*)Mem.Alloc((nuint)(MaxTokenBytes + 1) * (nuint)sizeof(GrammarState));
                Programs = (nuint*)Mem.AllocZeroed((nuint)MaskCacheSlots * (nuint)sizeof(nuint));
                Serials = (long*)Mem.AllocZeroed((nuint)MaskCacheSlots * sizeof(long));
                Hashes = (ulong*)Mem.AllocZeroed((nuint)MaskCacheSlots * sizeof(ulong));
                Depths = (int*)Mem.AllocZeroed((nuint)MaskCacheSlots * 4);
                Frames = (ulong*)Mem.AllocZeroed((nuint)MaskCacheSlots * GrammarState.MaxDepth * 3 * sizeof(ulong));
                Masks = (uint*)Mem.AllocZeroed((nuint)MaskCacheSlots * (nuint)words * 4);
            }
            catch
            {
                Free();
                throw;
            }
        }

        public void Free()
        {
            Mem.Free(WalkStates);
            Mem.Free(Programs);
            Mem.Free(Serials);
            Mem.Free(Hashes);
            Mem.Free(Depths);
            Mem.Free(Frames);
            Mem.Free(Masks);
        }
    }

    internal TokenTrie(TokenTrie source)
    {
        shared = true;
        vocab = source.vocab;
        maskWords = source.maskWords;
        edgeStart = source.edgeStart;
        edgeCount = source.edgeCount;
        edgeByte = source.edgeByte;
        edgeNode = source.edgeNode;
        tokenHead = source.tokenHead;
        tokenNext = source.tokenNext;
        safeMask = source.safeMask;
        special = source.special;
        specialCount = source.specialCount;
        specialBytes = source.specialBytes;
        specialLength = source.specialLength;
        pool = source.pool;
        workspace = new Workspace(maskWords);
    }

    public int Words => maskWords;

    public TokenTrie(Tokenizer tokenizer, int vocabSize, bool deferWorkspace = false)
    {
        vocab = vocabSize;
        maskWords = (vocab + 31) / 32;
        var children = new List<SortedDictionary<byte, int>> { new() };
        var heads = new List<int> { -1 };
        var next = new int[vocab];
        var safe = new uint[maskWords];
        var specials = new List<int>();
        var scratch = stackalloc byte[256];
        var poolBytes = new List<byte>();
        var specialOffsets = new List<int>();
        var specialLengths = new List<int>();
        for (var id = 0; id < Math.Min(vocab, tokenizer.PieceCount); id++)
        {
            if (tokenizer.PieceByteLength(id) > 256) continue;
            var length = tokenizer.ConstraintBytes(id, scratch);
            if (length == 0) continue;
            var node = 0;
            var plain = true;
            var quoted = false;
            for (var i = 0; i < length; i++)
            {
                var b = scratch[i];
                if (b < 0x20 || b == 0x7F) plain = false;
                if (b == '"' || b == '\\') { plain = false; quoted = true; }
                if (!children[node].TryGetValue(b, out var child))
                {
                    child = children.Count;
                    children.Add(new SortedDictionary<byte, int>());
                    heads.Add(-1);
                    children[node][b] = child;
                }
                node = child;
            }
            next[id] = heads[node];
            heads[node] = id;
            if (plain) safe[id / 32] |= 1u << (id % 32);
            else if (quoted)
            {
                specials.Add(id);
                specialOffsets.Add(poolBytes.Count);
                specialLengths.Add(length);
                for (var i = 0; i < length; i++) poolBytes.Add(scratch[i]);
            }
        }

        var edges = 0;
        foreach (var c in children) edges += c.Count;
        edgeStart = (int*)Mem.Alloc((nuint)children.Count * 4);
        edgeCount = (int*)Mem.Alloc((nuint)children.Count * 4);
        tokenHead = (int*)Mem.Alloc((nuint)children.Count * 4);
        edgeByte = (byte*)Mem.Alloc((nuint)Math.Max(1, edges));
        edgeNode = (int*)Mem.Alloc((nuint)Math.Max(1, edges) * 4);
        tokenNext = (int*)Mem.Alloc((nuint)vocab * 4);
        safeMask = (uint*)Mem.AllocZeroed((nuint)maskWords * 4);
        var cursor = 0;
        for (var n = 0; n < children.Count; n++)
        {
            edgeStart[n] = cursor;
            edgeCount[n] = children[n].Count;
            tokenHead[n] = heads[n];
            foreach (var pair in children[n]) { edgeByte[cursor] = pair.Key; edgeNode[cursor] = pair.Value; cursor++; }
        }
        for (var i = 0; i < vocab; i++) tokenNext[i] = i < next.Length ? next[i] : -1;
        for (var i = 0; i < maskWords; i++) safeMask[i] = safe[i];
        specialCount = specials.Count;
        special = (int*)Mem.Alloc((nuint)Math.Max(1, specialCount) * 4);
        specialLength = (int*)Mem.Alloc((nuint)Math.Max(1, specialCount) * 4);
        specialBytes = (byte**)Mem.Alloc((nuint)Math.Max(1, specialCount) * (nuint)sizeof(byte*));
        pool = (byte*)Mem.Alloc((nuint)Math.Max(1, poolBytes.Count));
        for (var i = 0; i < poolBytes.Count; i++) pool[i] = poolBytes[i];
        for (var i = 0; i < specialCount; i++)
        {
            special[i] = specials[i];
            specialLength[i] = specialLengths[i];
            specialBytes[i] = pool + specialOffsets[i];
        }
        if (!deferWorkspace)
        {
            try { workspace = new Workspace(maskWords); }
            catch { Dispose(); throw; }
        }
    }

    public void Allow(GrammarProgram* g, in GrammarState state, uint* mask)
    {
        if (state.Depth == 0)
        {
            Mem.Clear(mask, (nuint)maskWords * 4);
            return;
        }
        if (workspace.WalkStates == null) workspace = new Workspace(maskWords);
        fixed (GrammarState* start = &state)
        {
            if (start->Alternatives != 0)
            {
                Mem.Clear(mask, (nuint)maskWords * 4);
                Walk(g, start, mask);
                return;
            }
            var top = start->Frames + start->Depth - 1;
            var node = g->Nodes + top->Node * Kind.Fields;
            var freeString = node[0] == Kind.Str && top->Phase == 1 && node[1] < 0;
            Unsafe.SkipInit(out GrammarState keyState);
            var keyPtr = start;
            if (freeString)
            {
                GrammarState.Copy(start, &keyState);
                var kTop = keyState.Frames + keyState.Depth - 1;
                var minChars = Math.Max(0, node[2]);
                if (kTop->Aux > minChars) kTop->Aux = minChars;
                keyPtr = &keyState;
            }
            var hash = MaskSignature(g, keyPtr, out var depth);
            var slot = (int)(hash & (ulong)(MaskCacheSlots - 1));
            var maskBytes = (nuint)maskWords * 4;
            if (workspace.Programs[slot] == (nuint)g && workspace.Serials[slot] == g->Serial && workspace.Depths[slot] == depth && workspace.Hashes[slot] == hash && FramesEqual(slot, keyPtr, depth))
            {
                Buffer.MemoryCopy(workspace.Masks + (long)slot * maskWords, mask, maskBytes, maskBytes);
                return;
            }
            if (freeString)
            {
                Buffer.MemoryCopy(safeMask, mask, maskBytes, maskBytes);
                for (var i = 0; i < specialCount; i++)
                {
                    Unsafe.SkipInit(out GrammarState copy);
                    GrammarState.Copy(keyPtr, &copy);
                    var probe = new Tools.NoSink();
                    var ok = true;
                    for (var b = 0; b < specialLength[i] && ok; b++) ok = Grammar.Advance(g, &copy, specialBytes[i][b], ref probe);
                    if (ok) mask[special[i] / 32] |= 1u << (special[i] % 32);
                }
            }
            else
            {
                Mem.Clear(mask, maskBytes);
                Walk(g, keyPtr, mask);
            }
            workspace.Programs[slot] = (nuint)g;
            workspace.Serials[slot] = g->Serial;
            workspace.Depths[slot] = depth;
            workspace.Hashes[slot] = hash;
            var frames = (ulong*)keyPtr->Frames;
            var storedFrames = workspace.Frames + (long)slot * GrammarState.MaxDepth * 3;
            for (var i = 0; i < depth * 3; i++) storedFrames[i] = frames[i];
            Buffer.MemoryCopy(mask, workspace.Masks + (long)slot * maskWords, maskBytes, maskBytes);
        }
    }

    static ulong MaskSignature(GrammarProgram* g, GrammarState* state, out int depth)
    {
        depth = state->Depth;
        var hash = 1469598103934665603ul;
        hash = (hash ^ (ulong)(nuint)g) * 1099511628211ul;
        hash = (hash ^ (ulong)(uint)depth) * 1099511628211ul;
        hash = (hash ^ state->Primary.Route) * 1099511628211ul;
        var frames = (ulong*)state->Frames;
        for (var i = 0; i < depth * 3; i++) hash = (hash ^ frames[i]) * 1099511628211ul;
        return hash;
    }

    bool FramesEqual(int slot, GrammarState* state, int depth)
    {
        var frames = (ulong*)state->Frames;
        var stored = workspace.Frames + (long)slot * GrammarState.MaxDepth * 3;
        for (var i = 0; i < depth * 3; i++) if (stored[i] != frames[i]) return false;
        return true;
    }

    void Walk(GrammarProgram* g, GrammarState* start, uint* mask)
    {
        var states = workspace.WalkStates;
        var nodes = stackalloc int[MaxTokenBytes + 1];
        var cursors = stackalloc int[MaxTokenBytes + 1];
        GrammarState.Copy(start, states);
        nodes[0] = 0;
        cursors[0] = 0;
        var depth = 0;
        while (depth >= 0)
        {
            var node = nodes[depth];
            var index = cursors[depth];
            if (index >= edgeCount[node] || depth + 1 >= MaxTokenBytes) { depth--; continue; }
            cursors[depth]++;
            var edge = edgeStart[node] + index;
            GrammarState.Copy(states + depth, states + depth + 1);
            var sink = new Tools.NoSink();
            if (!Grammar.Advance(g, &states[depth + 1], edgeByte[edge], ref sink)) continue;
            var child = edgeNode[edge];
            for (var t = tokenHead[child]; t >= 0; t = tokenNext[t]) mask[t / 32] |= 1u << (t % 32);
            if (edgeCount[child] == 0) continue;
            depth++;
            nodes[depth] = child;
            cursors[depth] = 0;
        }
    }

    public void Dispose()
    {
        workspace.Free();
        if (shared) return;
        Mem.Free(edgeStart);
        Mem.Free(edgeCount);
        Mem.Free(tokenHead);
        Mem.Free(edgeByte);
        Mem.Free(edgeNode);
        Mem.Free(tokenNext);
        Mem.Free(safeMask);
        Mem.Free(special);
        Mem.Free(specialLength);
        Mem.Free(specialBytes);
        Mem.Free(pool);
    }
}
