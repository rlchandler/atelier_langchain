defmodule Atelier.Runtime.LangChain.Bounded do
  @moduledoc """
  `:while_needs_response`, with the turn cap actually applied.

  LangChain's own `:while_needs_response` mode does not call its
  `check_max_runs/2` step, so `max_runs:` is accepted and ignored: a model that
  answers with a tool call every time loops until something else stops it. On a
  real provider that is unbounded spend, and it is the kind of bug you find on an
  invoice.

  This is that mode plus the check, written against the framework's own step
  helpers so it stays the framework's loop rather than a reimplementation of one.
  `Atelier.Runtime.LangChain` runs every execution through it, which is why
  `:max_turns` means something here.

  Internal. The public API is `Atelier`.
  """

  @behaviour LangChain.Chains.LLMChain.Mode

  import LangChain.Chains.LLMChain.Mode.Steps

  alias LangChain.Chains.LLMChain

  @impl true
  def run(%LLMChain{needs_response: false} = chain, _opts), do: {:ok, chain}

  def run(%LLMChain{} = chain, opts) do
    chain = ensure_mode_state(chain)

    {:continue, chain}
    |> check_max_runs(opts)
    |> execute_tools()
    |> call_llm()
    |> continue_or_done(&run/2, opts)
  end
end
