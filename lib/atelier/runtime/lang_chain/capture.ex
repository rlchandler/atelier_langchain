defmodule Atelier.Runtime.LangChain.Capture do
  @moduledoc """
  Records what a chain did, as a trace.

  Where the Sagents adapter hangs capture off a middleware, this hangs it off
  the chain's own callbacks — and that difference is the most useful thing the
  second adapter found. `c:Atelier.Runtime.capture_middleware/1` is a Sagents
  shape: LangChain has no middleware, it has callbacks, so there is nothing to
  hand back and nothing to hand it to. The neutral question was never "which
  middleware records" but "does this run produce a trace", and this answers it
  without the library having to know either word.

  Every hook records and returns. A failure in here must never break a turn, so
  they are defensive to the point of paranoia — observability that can crash the
  thing it observes is worse than none.

  Internal. The public API is `Atelier`.
  """

  require Logger

  alias Atelier.Correlation
  alias Atelier.Correlation.Ambient
  alias Atelier.Runtime.LangChain.Serializer
  alias Atelier.Traces.Capture, as: Trace
  alias Atelier.Traces.Redactor

  @max_text 20_000

  @doc """
  The trace this run will be recorded under, or nil when capture is off.

  Asked once, before the run: a trace records fully or not at all, because a gap
  in a trace cannot be told from a thing that did not happen.
  """
  @spec open(keyword()) :: map() | nil
  def open(opts) do
    if Atelier.Observability.capture?(opts) do
      opts = Keyword.merge(Ambient.get(), opts)

      correlation = Map.new(Correlation.names(), fn name -> {name, Keyword.get(opts, name)} end)

      config =
        Map.merge(correlation, %{
          trace_id: Ecto.UUID.generate(),
          agent_id: Keyword.get(opts, :agent_id) || "unknown",
          agent_key: Keyword.get(opts, :agent_key),
          agent_version_id: Keyword.get(opts, :version_id),
          kind: to_string(Keyword.get(opts, :kind, "default")),
          composition_run_id: Keyword.get(opts, :composition_run_id),
          node_run_id: Keyword.get(opts, :node_run_id),
          stream_id: Keyword.get(opts, :stream_id),
          iteration: Keyword.get(opts, :iteration),
          node_label: Keyword.get(opts, :node_label)
        })

      config
    end
  end

  @doc "Record that the run started, with the messages it started from."
  @spec started(map() | nil, [struct()]) :: :ok
  def started(nil, _messages), do: :ok

  def started(config, messages) do
    meta =
      config
      |> Map.take(Correlation.names())
      |> Map.merge(%{
        agent_id: config.agent_id,
        agent_key: config.agent_key,
        agent_version_id: config.agent_version_id,
        kind: config.kind,
        delegated: false,
        composition_run_id: config[:composition_run_id],
        node_run_id: config[:node_run_id],
        stream: config[:stream_id],
        iteration: config[:iteration],
        node_label: config[:node_label]
      })

    emit(config, "trace_started", %{
      "trace" => Trace.trace_meta(meta),
      "state" => snapshot(messages)
    })

    emit(config, "state_before", snapshot(messages))
  end

  @doc """
  Record that the run finished, with the messages it ended on.

  `final?` is what lets the Collector mark the trace completed without the run
  having to tell it.
  """
  @spec finished(map() | nil, [struct()]) :: :ok
  def finished(nil, _messages), do: :ok

  def finished(config, messages),
    do: emit(config, "state_after", Map.put(snapshot(messages), "final?", true))

  @doc "Record that the run failed."
  @spec failed(map() | nil, term()) :: :ok
  def failed(nil, _reason), do: :ok

  def failed(config, reason),
    do: emit(config, "error", %{"source" => "chain", "message" => truncate(describe(reason))})

  @doc """
  The callbacks a chain fires, turned into trace events.

  `on_message_processed` is where the replay-grade `llm_interaction` comes from:
  the chain carries the exact messages sent, the tool definitions with their
  schemas, and the model with its params, so pairing the request with the
  response yields something re-runnable. That is what a fixture is made from.

  Streaming deltas are deliberately not captured — one event per token would
  drown every other signal in the timeline.
  """
  @spec callbacks(map() | nil) :: [map()]
  def callbacks(nil), do: []

  def callbacks(config) do
    [
      %{
        on_message_processed: fn chain, message ->
          cond do
            assistant?(message) ->
              emit(config, "llm_message", %{
                "message" => safe(&Serializer.serialize_message/1, message)
              })

              emit(config, "llm_interaction", interaction(chain, message))

            tool?(message) ->
              Enum.each(message.tool_results || [], &emit_tool_result(config, &1))

            true ->
              :ok
          end
        end,
        on_llm_token_usage: fn _chain, usage ->
          emit(config, "token_usage", Serializer.serialize_usage(usage))
        end,
        on_error: fn _chain, error ->
          emit(config, "error", %{"source" => "chain", "message" => truncate(describe(error))})
        end
      }
    ]
  end

  ## Internal -----------------------------------------------------------------

  # A tool's result is where the call is visible too: LangChain fires no
  # callback for "the model asked for this" separately from the message it asked
  # in, so the call comes off the assistant message and the result off the tool
  # message that answers it.
  defp emit_tool_result(config, result) do
    emit(config, "tool_call", %{
      "name" => Map.get(result, :name),
      "call_id" => Map.get(result, :tool_call_id),
      "arguments" => %{}
    })

    type = if Map.get(result, :is_error), do: "tool_error", else: "tool_result"
    body = redact(truncate(Serializer.text_of(Map.get(result, :content))))

    emit(config, type, %{
      "name" => Map.get(result, :name),
      "call_id" => Map.get(result, :tool_call_id),
      key_for(type) => body,
      "is_error" => Map.get(result, :is_error, false)
    })
  end

  defp key_for("tool_error"), do: "error"
  defp key_for(_type), do: "result"

  # The replay-grade record: the complete request paired with its response.
  defp interaction(chain, message) do
    model = Map.get(chain, :llm)
    {system, messages} = chain |> request_messages(message) |> split_system()

    %{
      "request" =>
        %{
          "system" => redact(system),
          "messages" => redact(safe(&Serializer.serialize_messages/1, messages, [])),
          "tools" => safe(&Serializer.serialize_tools/1, Map.get(chain, :tools) || [], [])
        }
        |> Map.merge(Serializer.serialize_model(model)),
      "response" => redact(safe(&Serializer.serialize_response/1, message, %{}))
    }
  end

  # `on_message_processed` fires with the response already appended, so the
  # request is everything before it.
  defp request_messages(chain, response) do
    messages = Map.get(chain, :messages) || []
    if List.last(messages) == response, do: Enum.drop(messages, -1), else: messages
  end

  # The system message is stored separately: it is the field a draft edits.
  defp split_system(messages) do
    case messages do
      [%{role: :system} = system | rest] -> {Serializer.text_of(system), rest}
      all -> {nil, all}
    end
  end

  defp snapshot(messages) do
    %{
      "messages" => redact(safe(&Serializer.serialize_messages/1, List.wrap(messages), [])),
      "todos" => [],
      "metadata" => %{}
    }
  end

  defp assistant?(%{role: :assistant}), do: true
  defp assistant?(_message), do: false

  defp tool?(%{role: :tool}), do: true
  defp tool?(_message), do: false

  defp emit(config, type, payload), do: Trace.emit(config.trace_id, type, payload)

  defp redact(term), do: Redactor.redact(term)

  # Timeline events are length-capped; `llm_interaction.request` never is,
  # because a truncated request is not replayable.
  defp truncate(text) when is_binary(text) and byte_size(text) > @max_text,
    do: binary_part(text, 0, @max_text) <> "… (truncated)"

  defp truncate(text), do: text

  defp safe(fun, arg, fallback \\ nil) do
    fun.(arg)
  rescue
    error ->
      Logger.warning("[atelier] trace serialization failed: #{Exception.message(error)}")
      fallback
  end

  defp describe(reason) when is_binary(reason), do: reason

  defp describe(%{message: message}) when is_binary(message), do: message

  defp describe(reason), do: inspect(reason)
end
