using System;
using System.Collections.Generic;
using System.Text.RegularExpressions;

namespace Needle;

internal sealed class TriggerNfa
{
    const int MaxPatternLength = 1024;
    const int MaxGroupDepth = 32;
    const int MaxStates = 512;
    const int MaxEmissions = 8 * MaxStates;

    enum Op { Empty, Sequence, Choice, Repeat, Char, Start, End, EndBeforeNewline, Boundary, NonBoundary, Accept, Split }

    readonly record struct Node(Op Op, int Left = 0, int Right = 0, int Min = 0, int Max = 0);
    readonly record struct State(Op Op, int Next = 0, int Other = 0, CharSet? Characters = null);

    readonly State[] states;
    readonly int entry;
    readonly CharSet? wordCharacters;

    TriggerNfa(State[] states, int entry, CharSet? wordCharacters)
    {
        this.states = states;
        this.entry = entry;
        this.wordCharacters = wordCharacters;
    }

    public int ScratchLength => 4 * states.Length;

    public static TriggerNfa? TryCompile(string pattern, CharacterSets characterSets)
    {
        if (pattern.Length > MaxPatternLength) return null;
        try { return new Compiler(pattern, characterSets).Compile(); }
        catch (UnsupportedPattern) { return null; }
        catch (ArgumentException) { return null; }
    }

    public bool IsMatch(ReadOnlySpan<char> text, Span<int> scratch)
    {
        var current = scratch.Slice(0, states.Length);
        var next = scratch.Slice(states.Length, states.Length);
        var visited = scratch.Slice(2 * states.Length, states.Length);
        var nextVisited = scratch.Slice(3 * states.Length, states.Length);
        visited.Clear();
        nextVisited.Clear();
        var count = 0;
        var previousWord = false;
        var beforeFinalNewline = text.Length > 0 && text[text.Length - 1] == '\n' ? text.Length - 1 : text.Length;
        for (var position = 0; position <= text.Length; position++)
        {
            var hasCharacter = position < text.Length;
            var character = hasCharacter ? text[position] : '\0';
            var currentWord = hasCharacter && wordCharacters?.Contains(character) == true;
            var boundary = currentWord != previousWord;
            var visit = position + 1;
            var nextCount = 0;
            Add(entry, current, visited, visit, ref count);
            for (var i = 0; i < count; i++)
            {
                var state = states[current[i]];
                switch (state.Op)
                {
                    case Op.Accept:
                        return true;
                    case Op.Char:
                        if (hasCharacter && state.Characters!.Contains(character))
                            Add(state.Next, next, nextVisited, visit + 1, ref nextCount);
                        break;
                    case Op.Split:
                        Add(state.Next, current, visited, visit, ref count);
                        Add(state.Other, current, visited, visit, ref count);
                        break;
                    case Op.Start when position == 0:
                    case Op.End when !hasCharacter:
                    case Op.EndBeforeNewline when position >= beforeFinalNewline:
                    case Op.Boundary when boundary:
                    case Op.NonBoundary when !boundary:
                        Add(state.Next, current, visited, visit, ref count);
                        break;
                }
            }
            var previous = current;
            current = next;
            next = previous;
            var previousVisited = visited;
            visited = nextVisited;
            nextVisited = previousVisited;
            count = nextCount;
            previousWord = currentWord;
        }
        return false;
    }

    static void Add(int state, Span<int> queue, Span<int> visited, int visit, ref int count)
    {
        if (visited[state] == visit) return;
        visited[state] = visit;
        queue[count++] = state;
    }

    internal sealed class CharacterSets
    {
        readonly Dictionary<string, CharSet> sets = new(StringComparer.Ordinal);
        string? alphabet;
        CharSet? boundary;

        public CharSet Get(string atom)
        {
            if (sets.TryGetValue(atom, out var set)) return set;
            alphabet ??= MakeAlphabet();
            var regex = new Regex("(?:" + atom + ")+", Triggers.Options, Regex.InfiniteMatchTimeout);
            var ranges = new List<uint>();
            for (var match = regex.Match(alphabet); match.Success; match = match.NextMatch())
                ranges.Add(CharSet.Range(match.Index, match.Index + match.Length - 1));
            set = new CharSet(ranges.ToArray());
            sets.Add(atom, set);
            return set;
        }

        public CharSet WordBoundaryCharacters()
        {
            if (boundary != null) return boundary;
            var separated = new char[2 * (char.MaxValue + 1)];
            for (var i = 0; i <= char.MaxValue; i++)
            {
                separated[2 * i] = (char)i;
                separated[2 * i + 1] = '!';
            }
            var text = new string(separated);
            var regex = new Regex(@"\G\b", Triggers.Options, Regex.InfiniteMatchTimeout);
            var ranges = new List<uint>();
            for (var i = 0; i <= char.MaxValue; i++)
            {
                if (!regex.IsMatch(text, 2 * i)) continue;
                var start = i;
                while (i < char.MaxValue && regex.IsMatch(text, 2 * (i + 1))) i++;
                ranges.Add(CharSet.Range(start, i));
            }
            return boundary = new CharSet(ranges.ToArray());
        }

        static string MakeAlphabet()
        {
            var chars = new char[char.MaxValue + 1];
            for (var i = 0; i < chars.Length; i++) chars[i] = (char)i;
            return new string(chars);
        }
    }

    internal sealed class CharSet
    {
        readonly uint[] ranges;

        public CharSet(uint[] ranges) => this.ranges = ranges;

        public static uint Range(int first, int last) => ((uint)first << 16) | (uint)last;

        public bool Contains(char character)
        {
            var low = 0;
            var high = ranges.Length - 1;
            while (low <= high)
            {
                var middle = (low + high) >> 1;
                var range = ranges[middle];
                if (character < range >> 16) high = middle - 1;
                else if (character > (ushort)range) low = middle + 1;
                else return true;
            }
            return false;
        }
    }

    sealed class UnsupportedPattern : Exception { }

    sealed class Compiler(string pattern, CharacterSets characterSets)
    {
        readonly List<Node> nodes = new();
        readonly List<string> atoms = new();
        readonly List<State> states = new();
        int position;
        int emissions;
        CharSet? wordCharacters;

        char Peek => position < pattern.Length ? pattern[position] : '\0';

        public TriggerNfa Compile()
        {
            var root = ParseChoice(0);
            if (position != pattern.Length) throw new UnsupportedPattern();
            var entry = Emit(root, AddState(new State(Op.Accept)));
            return new TriggerNfa(states.ToArray(), entry, wordCharacters);
        }

        int ParseChoice(int depth)
        {
            var choice = ParseSequence(depth);
            while (Take('|')) choice = AddNode(new Node(Op.Choice, choice, ParseSequence(depth)));
            return choice;
        }

        int ParseSequence(int depth)
        {
            if (SequenceEnded()) return AddNode(new Node(Op.Empty));
            var sequence = ParseRepeated(depth);
            while (!SequenceEnded()) sequence = AddNode(new Node(Op.Sequence, sequence, ParseRepeated(depth)));
            return sequence;
        }

        bool SequenceEnded() => position == pattern.Length || Peek is ')' or '|';

        int ParseRepeated(int depth)
        {
            var node = ParseAtom(depth);
            int min, max;
            switch (Peek)
            {
                case '*': min = 0; max = -1; position++; break;
                case '+': min = 1; max = -1; position++; break;
                case '?': min = 0; max = 1; position++; break;
                case '{':
                    var start = position++;
                    if (!IsDigit(Peek))
                    {
                        position = start;
                        return node;
                    }
                    min = ReadCount();
                    max = Take(',') ? (IsDigit(Peek) ? ReadCount() : -1) : min;
                    if (!Take('}') || (max >= 0 && max < min)) throw new UnsupportedPattern();
                    break;
                default: return node;
            }
            Take('?');
            return AddNode(new Node(Op.Repeat, node, Min: min, Max: max));
        }

        int ParseAtom(int depth)
        {
            var start = position;
            var character = pattern[position++];
            switch (character)
            {
                case '(':
                    if (depth == MaxGroupDepth || (Take('?') && !Take(':'))) throw new UnsupportedPattern();
                    var group = ParseChoice(depth + 1);
                    if (!Take(')')) throw new UnsupportedPattern();
                    return group;
                case '[':
                    ReadClass();
                    return AddAtom(pattern.Substring(start, position - start));
                case '\\':
                    var escape = ReadEscape(inClass: false);
                    return escape switch
                    {
                        'A' => AddNode(new Node(Op.Start)),
                        'Z' => AddNode(new Node(Op.EndBeforeNewline)),
                        'z' => AddNode(new Node(Op.End)),
                        'b' => AddNode(new Node(Op.Boundary)),
                        'B' => AddNode(new Node(Op.NonBoundary)),
                        _ => AddAtom(pattern.Substring(start, position - start)),
                    };
                case '^': return AddNode(new Node(Op.Start));
                case '$': return AddNode(new Node(Op.EndBeforeNewline));
                case '.': return AddAtom(".");
                case '*' or '+' or '?': throw new UnsupportedPattern();
                default: return AddAtom(Regex.Escape(character.ToString()));
            }
        }

        void ReadClass()
        {
            Take('^');
            Take(']');
            while (position < pattern.Length)
            {
                var character = pattern[position++];
                if (character == ']') return;
                if (character == '\\') ReadEscape(inClass: true);
                if (character == '-' && Peek == '[') throw new UnsupportedPattern();
            }
            throw new UnsupportedPattern();
        }

        char ReadEscape(bool inClass)
        {
            if (position == pattern.Length) throw new UnsupportedPattern();
            var escape = pattern[position++];
            switch (escape)
            {
                case 'p' or 'P':
                    if (!Take('{')) throw new UnsupportedPattern();
                    position = pattern.IndexOf('}', position) + 1;
                    if (position == 0) throw new UnsupportedPattern();
                    break;
                case 'x': position += 2; break;
                case 'u': position += 4; break;
                case 'c': position++; break;
                case 'w' or 'W' or 's' or 'S' or 'd' or 'D' or 'a' or 'b' or 'e' or 'f' or 'n' or 'r' or 't' or 'v':
                    break;
                case 'A' or 'Z' or 'z' or 'B' when !inClass:
                    break;
                default:
                    if (char.IsLetterOrDigit(escape) || escape == '_') throw new UnsupportedPattern();
                    break;
            }
            if (position > pattern.Length) throw new UnsupportedPattern();
            return escape;
        }

        int ReadCount()
        {
            var count = 0;
            while (IsDigit(Peek))
            {
                count = 10 * count + pattern[position++] - '0';
                if (count > MaxStates) throw new UnsupportedPattern();
            }
            return count;
        }

        static bool IsDigit(char character) => character is >= '0' and <= '9';

        bool Take(char character)
        {
            if (position == pattern.Length || Peek != character) return false;
            position++;
            return true;
        }

        int AddAtom(string atom)
        {
            var index = atoms.Count;
            atoms.Add(atom);
            return AddNode(new Node(Op.Char, index));
        }

        int AddNode(Node node)
        {
            var index = nodes.Count;
            nodes.Add(node);
            return index;
        }

        int AddState(State state)
        {
            if (states.Count == MaxStates) throw new UnsupportedPattern();
            var index = states.Count;
            states.Add(state);
            return index;
        }

        int Emit(int index, int next)
        {
            if (++emissions > MaxEmissions) throw new UnsupportedPattern();
            var node = nodes[index];
            switch (node.Op)
            {
                case Op.Empty: return next;
                case Op.Sequence: return Emit(node.Left, Emit(node.Right, next));
                case Op.Choice: return AddState(new State(Op.Split, Emit(node.Left, next), Emit(node.Right, next)));
                case Op.Repeat: return EmitRepeat(node, next);
                case Op.Char: return AddState(new State(Op.Char, next, Characters: characterSets.Get(atoms[node.Left])));
                case Op.Boundary:
                case Op.NonBoundary:
                    wordCharacters ??= characterSets.WordBoundaryCharacters();
                    break;
            }
            return AddState(new State(node.Op, next));
        }

        int EmitRepeat(Node repeat, int next)
        {
            var entry = next;
            if (repeat.Max < 0)
            {
                entry = AddState(default);
                states[entry] = new State(Op.Split, Emit(repeat.Left, entry), next);
            }
            else
            {
                for (var i = repeat.Min; i < repeat.Max; i++)
                    entry = AddState(new State(Op.Split, Emit(repeat.Left, entry), next));
            }
            for (var i = 0; i < repeat.Min; i++) entry = Emit(repeat.Left, entry);
            return entry;
        }
    }
}
