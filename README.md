# Atelier.LangChain

The [LangChain](https://hex.pm/packages/langchain) runtime adapter: builds a
chain from a definition, runs it, binds its tools, and records what it did.

Part of [Atelier](https://github.com/rlchandler/atelier). Start there.

## What it is

One package per agent framework, and this is the one for LangChain itself — for
a host running chains directly rather than through an agent layer. A host picks
its adapter in config and never calls it:

```elixir
config :atelier, runtime: Atelier.Runtime.LangChain
```

It implements `Atelier.Runtime` and passes `Atelier.Test.RuntimeConformance`,
the suite every adapter has to pass.

It also owns the conversion between LangChain messages and the stored trace
format, which is why `atelier_sagents` depends on it: Sagents messages are
LangChain messages, and one conversion cannot disagree with itself.

## Where it runs

It builds against `atelier_runner` — the part of Atelier that runs agents —
not against `atelier`, so a sandbox with no database installs the adapter and
the runner and nothing else. See
[`docs/remote-runner.md`](https://github.com/rlchandler/atelier/blob/main/docs/remote-runner.md).

## Install

```elixir
{:atelier_langchain, github: "rlchandler/atelier_langchain"}
```

Not on Hex yet.

## License

Apache-2.0.
