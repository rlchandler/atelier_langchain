defmodule Atelier.Runtime.LangChain.Replay do
  @moduledoc """
  One request, one response, and nothing executed.

  The cheapest real run: a definition becomes a model call, the answer comes
  back, and the result is shaped as an execution with a single interaction so
  nothing downstream has to ask which kind of run it is looking at.

  `:chat_model` is honoured here as it is everywhere else. It was not, once: a
  replay built the definition's model and dropped the one the caller had already
  built, so a host that resolves models through its own config layers got a
  different model in a replay than in a run.

  **`ChatModel.call/3`, never a chain.** That is the whole safety property of
  this mode. A chain executes the tool functions it was given; a direct call
  returns a tool call to look at. The tools handed over here carry stub
  implementations that are never reached, because a request that could carry
  executable code would make the guarantee depend on nobody making a mistake.

  Shared by every adapter built on LangChain, because a replay does not involve
  a framework's agent at all — it involves its chat model, and that is this
  package's.

  Internal. The public API is `Atelier`.
  """

  alias Atelier.Definition
  alias Atelier.Request
  alias Atelier.Runtime.LangChain.Models
  alias Atelier.Runtime.LangChain.Serializer
  alias Atelier.Runtime.LangChain.Tools
  alias LangChain.Message

  @doc "Run `definition` against `input` as one model call."
  @spec run(Definition.t(), map(), keyword()) :: {:ok, map()} | {:error, term()}
  def run(%Definition{} = definition, input, opts \\ []) do
    started = System.monotonic_time(:millisecond)

    on_event = Keyword.get(opts, :on_event)
    opts = Atelier.Runtime.LangChain.Streaming.model_opts(opts, definition)

    with {:ok, request} <- Request.build(definition, input, opts),
         {:ok, model} <- Models.resolve(definition, opts) do
      {messages, tools} = rebuild(request)
      model = Atelier.Runtime.LangChain.Streaming.attach(model, on_event)

      case call(model, messages, tools) do
        {:ok, response} ->
          Atelier.Runtime.LangChain.Streaming.message(on_event, response)

          {:ok, one_turn(request, response, System.monotonic_time(:millisecond) - started)}

        {:error, reason} ->
          {:error, reason}
      end
    end
  end

  @doc """
  The messages and tool definitions a captured request rebuilds into.

  What a replay sends, minus the model. For a host's fidelity test: an unedited
  capture has to rebuild into the request that was sent, or no comparison built
  on a replay means anything.
  """
  @spec rebuild(map()) :: {[struct()], [struct()]}
  def rebuild(request) when is_map(request) do
    system =
      for text <- [request["system"]],
          is_binary(text) and text != "",
          do: Message.new_system!(text)

    messages = system ++ Serializer.deserialize_messages(request["messages"] || [])

    {messages, Tools.unreachable(request["tools"] || [])}
  end

  @doc """
  A single request and response, as an execution.

  A replay is an execution with one interaction, so nothing downstream has to
  ask which shape it is looking at.
  """
  @spec one_turn(map(), term(), non_neg_integer()) :: map()
  def one_turn(request, response, latency) do
    message = extract_message(response)
    usage = usage_of(message)
    content = Serializer.text_of(message)

    %{
      mode: :replay,
      interactions: [
        %{
          "request" => request,
          "response" => %{"content" => content},
          "tool_calls" => Enum.map(tool_calls_of(message), &tool_call/1),
          "tool_results" => [],
          "token_usage" => usage,
          "latency_ms" => latency
        }
      ],
      final_message: %{"content" => content},
      token_usage: usage,
      latency_ms: latency
    }
  end

  @doc "Call a chat model, turning a raise or an exit into a result."
  @spec call(struct(), [struct()], [struct()]) :: {:ok, term()} | {:error, term()}
  def call(model, messages, tools) do
    module = model.__struct__

    case module.call(model, messages, tools) do
      # A model asked to stream answers with its deltas rather than a message;
      # merged, they are the message it would have answered with.
      {:ok, [%LangChain.MessageDelta{} | _] = deltas} -> from_deltas(deltas)
      {:ok, [[%LangChain.MessageDelta{} | _] | _] = deltas} -> from_deltas(List.flatten(deltas))
      other -> other
    end
  rescue
    error -> {:error, Exception.message(error)}
  catch
    :exit, reason -> {:error, "provider call exited: #{inspect(reason)}"}
  end

  defp from_deltas(deltas) do
    deltas
    |> LangChain.MessageDelta.merge_deltas()
    |> LangChain.MessageDelta.to_message()
  end

  @doc "A tool call as the neutral shape."
  @spec tool_call(term()) :: map()
  def tool_call(call) do
    %{
      "call_id" => Map.get(call, :call_id),
      "name" => Map.get(call, :name),
      "arguments" => Map.get(call, :arguments) || %{}
    }
  end

  @doc "The usage a provider reported, or an empty map."
  @spec usage_of(term()) :: map()
  def usage_of(%{metadata: %{usage: usage}}) when is_map(usage),
    do: usage |> Map.take([:input, :output]) |> Map.new(fn {k, v} -> {to_string(k), v} end)

  def usage_of(_message), do: %{}

  # A provider may answer with a message or a list of them.
  defp extract_message([message | _]), do: message
  defp extract_message(message), do: message

  defp tool_calls_of(%{tool_calls: calls}) when is_list(calls), do: calls
  defp tool_calls_of(_message), do: []
end
