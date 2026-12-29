using System;
using System.IO;

namespace Needle;

internal sealed class SpeechModelState
{
    public readonly ModelState Model;

    public SpeechModelState(ModelState model) => Model = model;
}

public readonly struct SpeechModel : IDisposable, IEquatable<SpeechModel>
{
    readonly int slot;
    readonly int generation;

    SpeechModel(int slot, int generation)
    {
        this.slot = slot;
        this.generation = generation;
    }

    public static SpeechModel Open(string path) => Adopt(Model.Open(path));

    public static SpeechModel Open(string path, bool prefault) => Adopt(Model.Open(path, prefault));

    public static unsafe SpeechModel FromMemory(byte* data, nuint length) => Adopt(Model.FromMemory(data, length));

    public static SpeechModel FromBytes(byte[] bytes) => Adopt(Model.FromBytes(bytes));

    public static SpeechModel FromStream(Stream stream) => Adopt(Model.FromStream(stream));

    public static bool TryOpen(string path, out SpeechModel model, out NeedleError error)
    {
        model = default;
        error = NeedleError.None;
        try
        {
            model = Open(path);
            return true;
        }
        catch (Exception exception)
        {
            error = NeedleModel.Classify(exception);
            return false;
        }
    }

    static unsafe SpeechModel Adopt(Model model)
    {
        if (model.Audio == null)
        {
            model.Dispose();
            throw new InvalidDataException("this .cact has no speech model; open a Whistle model such as whistle.cact");
        }
        HandleTable<SpeechModelState>.Add(new SpeechModelState(new ModelState(model)), out var slot, out var generation);
        return new SpeechModel(slot, generation);
    }

    public bool IsOpen => HandleTable<SpeechModelState>.TryGet(slot, generation, out _);

    internal SpeechModelState State => HandleTable<SpeechModelState>.Get(slot, generation, nameof(SpeechModel));

    public Model Engine => State.Model.Model;

    public Transcriber Transcriber(in TranscriberOptions options = default) => Needle.Transcriber.Create(State.Model, options);

    public bool TryTranscriber(in TranscriberOptions options, out Transcriber transcriber, out NeedleError error)
    {
        transcriber = default;
        error = NeedleError.None;
        if (!HandleTable<SpeechModelState>.TryGet(slot, generation, out var state))
        {
            error = NeedleError.Disposed;
            return false;
        }
        try
        {
            transcriber = Needle.Transcriber.Create(state.Model, options);
            return true;
        }
        catch (Exception exception)
        {
            error = NeedleModel.Classify(exception);
            return false;
        }
    }

    public void Dispose() => HandleTable<SpeechModelState>.Remove(slot, generation)?.Model.Release();

    public bool Equals(SpeechModel other) => slot == other.slot && generation == other.generation;

    public override bool Equals(object? obj) => obj is SpeechModel other && Equals(other);

    public override int GetHashCode() => (slot * 397) ^ generation;

    public static bool operator ==(SpeechModel left, SpeechModel right) => left.Equals(right);

    public static bool operator !=(SpeechModel left, SpeechModel right) => !left.Equals(right);
}

public struct TranscriberOptions
{
    public const int UpstreamBeamWidth = 3;

    public static TranscriberOptions Default => default;

    public int Threads { get; set; }

    public ThreadPolicy? Threading { get; set; }

    public int BeamWidth { get; set; }

    public Toggle Words { get; set; }

    public int MaxSeconds { get; set; }

    public int MaxTextBytes { get; set; }

    internal readonly ThreadPolicy Policy => Threading ?? ThreadPolicy.Default.WithThreads(Threads > 0 ? Threads : ThreadPolicy.AutoThreads);

    internal readonly int Beam => BeamWidth > 0 ? BeamWidth : UpstreamBeamWidth;

    internal readonly int Seconds => MaxSeconds > 0 ? MaxSeconds : 120;

    internal readonly int TextBytes => MaxTextBytes > 0 ? MaxTextBytes : 16 * 1024;
}
