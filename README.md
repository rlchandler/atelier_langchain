# Atelier.LangChain

**The [LangChain](https://hex.pm/packages/langchain) runtime adapter for
Atelier.** It turns a stored Atelier agent definition into a LangChain chain,
binds its tools to your modules, runs it, and records what it did as a trace.

It is part of [Atelier](https://github.com/rlchandler/atelier), a library for
versioned agent definitions in Elixir: edit a prompt, test it, review the
change, publish it without a deploy and roll it back. **If you are new to
Atelier, start with the [main README](https://github.com/rlchandler/atelier#readme).**

> **Status: pre-release.** Not on Hex yet. Install from git.

## What it does

Atelier stores what an agent *is*. A runtime adapter is what turns that into
something that runs in a particular framework. There is one adapter per
framework, and this one is for applications that run LangChain chains directly
rather than through an agent layer. (For [Sagents](https://hex.pm/packages/sagents)
agents, use [`atelier_sagents`](https://github.com/rlchandler/atelier_sagents).)

- It implements `Atelier.Runtime` and passes `Atelier.Test.RuntimeConformance`,
  the suite every adapter must pass.
- It owns the conversion between LangChain messages and Atelier's stored trace
  format. `atelier_sagents` builds on it for that reason: Sagents messages are
  LangChain messages, so there is one conversion, not two that must agree.
- It builds against `atelier_runner`, not `atelier`, so a sandbox with no
  database can install just the runner and this adapter.

## Installation

```elixir
# mix.exs
def deps do
  [
    {:atelier, github: "rlchandler/atelier"},
    {:atelier_langchain, github: "rlchandler/atelier_langchain"}
  ]
end
```

Requires Elixir 1.15 or later. Follow the main README's
[installation steps](https://github.com/rlchandler/atelier#installation) for the
rest of the setup (repo, migrations, supervision tree).

## Usage

You select the adapter in config, and then never call it directly. Atelier calls
it for you:

```elixir
# config/config.exs
config :atelier,
  repo: MyApp.Repo,
  pubsub: MyApp.PubSub,
  runtime: Atelier.Runtime.LangChain,
  providers: [
    anthropic: [
      module: LangChain.ChatModels.ChatAnthropic,
      api_key: {:system, "ANTHROPIC_API_KEY"}
    ]
  ],
  tools: [MyApp.Tools.Weather]
```

Then build an agent by key. The live version's prompt, model and tools come
from the database, with the prompt's variables filled from `context:`:

```elixir
{:ok, agent} = Atelier.build_agent("support", agent_id: conversation_id, context: %{"customer" => name})
```

In a sandbox with no database, configure `:atelier_runner` instead of `:atelier`
with the same `runtime:` key. See
[`docs/remote-runner.md`](https://github.com/rlchandler/atelier/blob/main/docs/remote-runner.md).

The [atelier_examples](https://github.com/rlchandler/atelier_examples)
repository has complete host applications. They use the Sagents adapter, and
switching one to this adapter is the `runtime:` line above.

## Contributing

Contributions are welcome. For anything larger than a small fix, please open an
issue first.

The suite uses `atelier` as a test dependency and needs Postgres. It connects as
`PGUSER`/`PGPASSWORD`/`PGHOST`, falling back to your local user, or reads a
gitignored `config/test_local.exs`.

```bash
git clone https://github.com/rlchandler/atelier_langchain.git
cd atelier_langchain
mix setup       # deps.get, and create the test database
mix test
mix precommit   # what CI runs: warnings as errors, formatting, tests
```

The toolchain is pinned in `.tool-versions` (Elixir 1.19.2 on OTP 28.2). To test
against local checkouts of the other Atelier packages, clone them side by side
and set `ATELIER_DEPS=path`. CI checks out sibling branches with the same name
as yours. See [Contributing](https://github.com/rlchandler/atelier#contributing)
in the main README for the full workflow.

## License

Licensed under the [Apache License, Version 2.0](https://github.com/rlchandler/atelier_langchain/blob/main/LICENSE).

Unless you explicitly state otherwise, any contribution you intentionally submit
for inclusion in this work is licensed as above, without any additional terms or
conditions.
