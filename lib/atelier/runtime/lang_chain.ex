defmodule Atelier.Runtime.LangChain do
  @moduledoc """
  Builds and runs a `LangChain.Chains.LLMChain` from a definition.

  The second adapter, and the reason the first one's shape can be trusted. A
  definition, a provider table, a tool catalog and a trace format that only one
  framework had ever read are a format nobody can write an adapter against; this
  is that adapter, written against the same ports a third one would use.

  ## What is here and what is shared

  What is *this framework's* — a chain, its callbacks, the way a turn repeats
  while a tool is outstanding — is here. What is LangChain's but not the chain's
  — building a chat model from the provider table, binding a tool, converting a
  message to the stored shape, running a replay — is in the sibling modules of
  this package, because `atelier_sagents` needs exactly the same thing. Sagents
  is a layer on LangChain, so its messages *are* LangChain messages.

  ## No middleware

  LangChain has no middleware concept, so `middleware_catalog/0` answers `[]`
  and a definition naming middleware is refused by the publish gate under this
  runtime. That is the correct outcome rather than a gap: "this arrangement needs
  a summarizer and this framework has none" is a thing a reviewer should be told
  before it ships, not after.

  ## No interrupts

  `capabilities/0` says so. A tool that needs a person's approval mid-turn is a
  framework feature, and this one answers a tool call or fails.

  Internal. The public API is `Atelier`.
  """

  @behaviour Atelier.Runtime

  require Logger

  alias Atelier.Definition
  alias Atelier.Request
  alias Atelier.Runtime.LangChain.Capture
  alias Atelier.Runtime.LangChain.Models
  alias Atelier.Runtime.LangChain.Replay
  alias Atelier.Runtime.LangChain.Serializer
  alias Atelier.Runtime.LangChain.Streaming
  alias Atelier.Runtime.LangChain.Tools
  alias LangChain.Chains.LLMChain
  alias LangChain.Message

  # LangChain's own default, named here so `:max_turns` has something to be an
  # override of and a reader can see what an unbounded-looking run is bounded by.
  # The cap is applied by `Atelier.Runtime.LangChain.Bounded`, because the
  # framework's own loop accepts it and does not check it.
  @default_max_turns 25

  @impl Atelier.Runtime
  def capabilities, do: %{modes: Atelier.Runtime.modes(), interrupts: false, streaming: true}

  @impl Atelier.Runtime
  def run(%Definition{} = definition, input, opts \\ []) do
    case Keyword.get(opts, :mode, :replay) do
      :replay -> Replay.run(definition, input, opts)
      mode -> execute(definition, input, mode, opts)
    end
  end

  @impl Atelier.Runtime
  def rebuild_request(request) when is_map(request), do: Replay.rebuild(request)

  @impl Atelier.Runtime
  def chat_model(spec, opts \\ []) when is_map(spec),
    do:
      Models.build(spec, %Definition{agent_key: "chat_model"}, Keyword.get(opts, :model_opts, []))

  @doc """
  The middleware this framework ships: none.

  Answering `[]` rather than leaving the callback unimplemented, because the two
  mean different things to `Atelier.Middleware.Modules` — unimplemented is "ask
  the host", and this is "there is nothing to ask about".
  """
  @impl Atelier.Runtime
  def middleware_catalog, do: []

  @doc """
  Build the chain, without running it.

  The options a definition cannot know, and that a call site does:

    * `:chat_model` — a model the caller already built, over the definition's spec
    * `:model_opts` — `temperature`, `stream`, `json_schema`, over the definition's
    * `:tools` — already-built functions, replacing the definition's
    * `:system_prompt` — replaces the definition's rendered prompt
    * `:context` — values for the prompt's declared variables
    * `:tool_context` — handed to tool implementations as their second argument
    * `:mode` — `:integration` binds each tool to its implementation, `:stubbed`
      answers from `:tool_stubs`
    * `:callbacks` — extra chain callbacks, appended to capture's own
    * `:on_event` — stream what the chain does (`Atelier.Runtime`); asks the
      model to stream unless `:model_opts` or the definition said not to
  """
  @impl Atelier.Runtime
  def build(%Definition{} = definition, opts \\ []) do
    opts = Streaming.model_opts(opts, definition)

    with {:ok, model} <- Models.resolve(definition, opts) do
      attrs = %{
        llm: model,
        custom_context: Keyword.get(opts, :tool_context),
        verbose: false
      }

      chain =
        attrs
        |> LLMChain.new!()
        |> LLMChain.add_tools(Tools.given(opts) || Tools.for_definition(definition, opts))

      chain =
        opts
        |> Keyword.get(:on_event)
        |> Streaming.chain_callbacks()
        |> Enum.reduce(chain, &LLMChain.add_callback(&2, &1))

      {:ok, chain}
    end
  rescue
    error -> {:error, Exception.message(error)}
  end

  @doc "The plain text of a message, a content part, or a list of either."
  @spec text_of(term()) :: String.t()
  defdelegate text_of(content), to: Serializer

  ## Execution ----------------------------------------------------------------

  defp execute(definition, input, mode, opts) do
    started = System.monotonic_time(:millisecond)
    trace = Capture.open(Keyword.put_new(opts, :agent_key, definition.agent_key))

    with {:ok, chain} <- build(definition, Keyword.put(opts, :mode, mode)),
         {:ok, messages} <- seed(definition, input, opts) do
      Capture.started(trace, messages)

      chain
      |> LLMChain.add_messages(messages)
      |> LLMChain.add_callback(callbacks(trace, opts))
      |> LLMChain.run(run_opts(definition, opts))
      |> finish(trace, mode, started, opts)
    else
      {:error, reason} ->
        Capture.failed(trace, reason)
        {:error, reason}
    end
  rescue
    # A framework that raises is a result about the definition, not a crash of
    # the builder around it.
    error -> {:error, Exception.message(error)}
  catch
    :exit, reason -> {:error, "chain exited: #{inspect(reason)}"}
  end

  defp callbacks(trace, opts) do
    case Capture.callbacks(trace) ++ List.wrap(Keyword.get(opts, :callbacks, [])) do
      [] -> %{}
      [one] -> one
      several -> Enum.reduce(several, %{}, &Map.merge(&2, &1))
    end
  end

  # `with_fallbacks:` is opted into by *presence*: the key with a nil value still
  # routes the run through the fallback machinery, which then asks the model
  # whether to retry. So the key is added only when there is something to fall
  # back to, and a definition that declares none runs the plain path.
  defp run_opts(definition, opts) do
    base = [
      mode: Atelier.Runtime.LangChain.Bounded,
      max_runs: Keyword.get(opts, :max_turns, @default_max_turns)
    ]

    case Models.fallbacks(definition, opts) do
      nil -> base
      models -> Keyword.put(base, :with_fallbacks, models)
    end
  end

  defp finish({:ok, %LLMChain{} = chain}, trace, mode, started, opts) do
    Capture.finished(trace, chain.messages)
    {:ok, execution(chain, mode, started, opts)}
  end

  defp finish({:error, %LLMChain{} = chain, reason}, trace, _mode, _started, _opts) do
    Capture.failed(trace, reason)
    _ = chain
    {:error, describe(reason)}
  end

  defp finish({:error, reason}, trace, _mode, _started, _opts) do
    Capture.failed(trace, reason)
    {:error, describe(reason)}
  end

  defp finish(other, trace, _mode, _started, _opts) do
    Capture.failed(trace, other)
    {:error, {:unexpected_result, other}}
  end

  # Everything crossing back is a plain map. A `%Message{}` reaching the rest of
  # the library would make a third adapter a rewrite rather than a module.
  defp execution(%LLMChain{} = chain, mode, started, opts) do
    interactions = interactions(chain.messages)

    %{
      mode: mode,
      interactions: interactions,
      final_message: final_message(interactions),
      latency_ms: System.monotonic_time(:millisecond) - started,
      state: %{"todos" => [], "metadata" => %{}},
      middleware: [],
      stubbed_tools:
        if(mode == :stubbed, do: Map.keys(Keyword.get(opts, :tool_stubs, %{})), else: [])
    }
  end

  defp final_message([]), do: nil
  defp final_message(interactions), do: List.last(interactions)["response"]

  # One interaction per assistant turn, carrying whatever tool traffic followed
  # it. The messages are the record the chain kept; this reshapes rather than
  # re-deriving, so the transcript cannot disagree with what actually ran.
  defp interactions(messages) do
    messages
    |> List.wrap()
    |> Enum.filter(&(&1.role in [:assistant, :tool]))
    |> Enum.chunk_by(& &1.role)
    |> Enum.reduce([], &fold_turn/2)
    |> Enum.reverse()
  end

  defp fold_turn([%{role: :assistant} | _] = turn, acc) do
    Enum.reduce(turn, acc, fn message, inner ->
      [
        %{
          "request" => %{},
          "response" => %{"content" => Serializer.text_of(message)},
          "tool_calls" => Enum.map(message.tool_calls || [], &Replay.tool_call/1),
          "tool_results" => []
        }
        | inner
      ]
    end)
  end

  defp fold_turn([%{role: :tool} | _] = turn, [latest | rest]) do
    results =
      Enum.flat_map(turn, fn message ->
        Enum.map(message.tool_results || [], &tool_result/1)
      end)

    [Map.update(latest, "tool_results", results, &(&1 ++ results)) | rest]
  end

  # A tool turn with no assistant turn before it cannot happen in a chain, but a
  # crash mid-run can leave the messages in any order, and losing the results is
  # worse than an interaction with an empty request.
  defp fold_turn([%{role: :tool} | _] = turn, []) do
    results =
      Enum.flat_map(turn, fn message ->
        Enum.map(message.tool_results || [], &tool_result/1)
      end)

    [%{"request" => %{}, "response" => %{}, "tool_calls" => [], "tool_results" => results}]
  end

  defp fold_turn(_turn, acc), do: acc

  defp tool_result(result) do
    %{
      "call_id" => Map.get(result, :tool_call_id),
      "name" => Map.get(result, :name),
      "content" => Serializer.text_of(Map.get(result, :content)),
      "is_error" => Map.get(result, :is_error, false)
    }
  end

  ## Input --------------------------------------------------------------------

  # The messages a run starts from: the definition's rendered prompt as a system
  # message, then whatever the input carried.
  defp seed(definition, input, opts) do
    system =
      case Keyword.get(opts, :system_prompt) || system_prompt(definition, opts) do
        text when is_binary(text) and text != "" -> [Message.new_system!(text)]
        _ -> []
      end

    {:ok, system ++ (input |> fetch("messages") |> List.wrap() |> messages_from())}
  rescue
    error -> {:error, "could not build the starting messages: #{Exception.message(error)}"}
  end

  # A fixture written by hand carries `role` and `content` and nothing else; one
  # captured from a trace carries messages as they were serialised — content as
  # parts, tool calls, status — and only the full deserialiser reads those back
  # faithfully. Try it first, and keep the plain mapping for the plain shape.
  defp messages_from([]), do: []

  defp messages_from(raw) when is_list(raw) do
    case Serializer.deserialize_messages(raw) do
      restored when length(restored) == length(raw) -> restored
      _ -> Enum.map(raw, &message/1)
    end
  end

  defp message(%{"role" => "assistant"} = m), do: Message.new_assistant!(%{content: m["content"]})
  defp message(%{"role" => "system"} = m), do: Message.new_system!(m["content"])
  defp message(%{"role" => _} = m), do: Message.new_user!(m["content"] || "")
  defp message(content) when is_binary(content), do: Message.new_user!(content)

  # The definition's prompt with its context variables filled — the same
  # substitution the builder does, through the same code, so an experiment and a
  # deploy cannot render the prompt differently.
  #
  # A required variable nothing filled renders empty and is logged, rather than
  # raising or substituting a different prompt. A visible hole plus a loud log is
  # the failure that gets diagnosed.
  defp system_prompt(definition, opts) do
    case Request.render_system_leniently(definition, Keyword.get(opts, :context, %{})) do
      {prompt, []} ->
        prompt

      {prompt, missing} ->
        Logger.error(
          "[atelier] #{definition.agent_key}: no value for " <>
            "#{Enum.join(missing, ", ")} — rendered blank"
        )

        prompt
    end
  end

  defp fetch(input, key) when is_map(input),
    do: Map.get(input, key) || Map.get(input, String.to_existing_atom(key))

  defp fetch(_input, _key), do: nil

  defp describe(%{message: message}) when is_binary(message), do: message
  defp describe(reason) when is_binary(reason), do: reason
  defp describe(reason), do: inspect(reason)
end
