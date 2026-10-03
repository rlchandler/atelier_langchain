defmodule Atelier.Runtime.LangChain.Serializer do
  @moduledoc """
  Converts between LangChain structs and the neutral shapes this library
  stores — and back again, which is what makes replay possible.

  This is LangChain's half of `Atelier.Traces.Payload`. That module says what a
  stored event must look like; this one is how this framework's structs become
  it.

  Messages are `Atelier.Runtime.LangChain.Messages`; tools, model params and
  responses are here. Every adapter built on LangChain shares this, including
  `atelier_sagents` — Sagents is a layer on LangChain, so its messages *are*
  LangChain messages, and two copies of this that had to agree would not.

  The round trip is a hard contract: an unedited `llm_interaction` must rebuild
  into a request identical to the one that was sent. If it does not, every
  comparison built on a replay is meaningless.

  Its own package, because the trace format's neutrality has to mean something:
  nothing downstream of capture reads LangChain, and this is the only place that
  turns one into the other.

  Internal. The public API is `Atelier`.
  """

  alias Atelier.Runtime.LangChain.Messages
  alias LangChain.Function

  @doc "Serialize a list of `%LangChain.Message{}` to JSON-safe maps."
  @spec serialize_messages([struct()]) :: [map()]
  defdelegate serialize_messages(messages), to: Messages, as: :serialize

  @doc "Rebuild `%LangChain.Message{}` structs from serialized maps."
  @spec deserialize_messages([map()]) :: [struct()]
  defdelegate deserialize_messages(messages), to: Messages, as: :deserialize

  @doc "Serialize one message (a model response) to a JSON-safe map."
  @spec serialize_message(struct() | nil) :: map() | nil
  defdelegate serialize_message(message), to: Messages, as: :serialize_one

  # ---------------------------------------------------------------------------
  # Tools
  # ---------------------------------------------------------------------------

  @doc """
  Serialize tool definitions — name, description, and JSON schema.

  Descriptions and schemas are prompt surface, and frequently the real bug, so
  they're captured in full and editable in an experiment.
  """
  @spec serialize_tools([struct()]) :: [map()]
  def serialize_tools(tools) when is_list(tools) do
    Enum.map(tools, fn tool ->
      %{
        "name" => tool.name,
        "description" => tool.description,
        "parameters_schema" => tool.parameters_schema || schema_from_params(tool),
        "strict" => Map.get(tool, :strict, false)
      }
    end)
  end

  def serialize_tools(_), do: []

  @doc """
  Rebuild tool definitions as `%LangChain.Function{}` structs with **stub
  implementations**.

  Replay calls `ChatModel.call/3` directly rather than `LLMChain.run/2`, so no
  tool is ever executed — a tool call in the response comes back as a `%ToolCall{}`
  struct we display. The stub exists only to satisfy the struct's validation and
  is unreachable by construction.
  """
  @spec deserialize_tools([map()]) :: [struct()]
  def deserialize_tools(tools) when is_list(tools) do
    Enum.map(tools, fn tool ->
      Function.new!(%{
        name: tool["name"],
        description: tool["description"],
        parameters_schema: tool["parameters_schema"],
        strict: tool["strict"] || false,
        function: fn _args, _context -> {:ok, ""} end
      })
    end)
  end

  def deserialize_tools(_), do: []

  # ---------------------------------------------------------------------------
  # Models
  # ---------------------------------------------------------------------------

  @doc """
  Serialize a chat model to `{provider, model, params}` — **never the api key**.

  Params are the ones a prompt experiment can meaningfully change: temperature,
  structured-output schema, streaming, and the endpoint.
  """
  @spec serialize_model(struct() | nil) :: map()
  def serialize_model(nil), do: %{}

  def serialize_model(model) do
    %{
      "provider" => provider_of(model) |> to_string(),
      "model" => Map.get(model, :model),
      "params" =>
        %{
          "temperature" => Map.get(model, :temperature),
          # Required by some providers and read back by
          # `Atelier.Runs.Execution.captured_definition/2`, which looked for it before
          # anything recorded it — so a capture could not rebuild a request for
          # a provider that demands one.
          "max_tokens" => Map.get(model, :max_tokens),
          "json_response" => Map.get(model, :json_response),
          "json_schema" => Map.get(model, :json_schema),
          "stream" => Map.get(model, :stream),
          "endpoint" => Map.get(model, :endpoint)
        }
        |> Enum.reject(fn {_k, v} -> is_nil(v) end)
        |> Map.new()
    }
  end

  @doc """
  The provider atom for a chat-model struct.

  Grok is OpenAI-compatible at the x.ai endpoint, so the struct alone is
  ambiguous — the endpoint disambiguates.
  """
  @spec provider_of(struct()) :: atom()
  def provider_of(%module{} = model) do
    case Module.split(module) |> List.last() do
      "ChatAnthropic" -> :anthropic
      "ChatGoogleAI" -> :google
      "ChatMistralAI" -> :mistral
      "ChatDeepSeek" -> :deepseek
      "ChatOllamaAI" -> :ollama
      "ChatOpenAI" -> if grok_endpoint?(model), do: :grok, else: :openai
      _ -> :unknown
    end
  end

  def provider_of(_), do: :unknown

  @doc "Known provider names, as strings — the allowlist for untrusted imports."
  @spec provider_names() :: [String.t()]
  def provider_names, do: ~w(anthropic openai google mistral deepseek grok ollama)

  @doc """
  Map a provider name from stored or imported data to an atom, safely.

  Never `String.to_atom/1`: imported experiment files are untrusted input, and an
  unbounded atom table is a denial-of-service waiting to happen.
  """
  @spec provider_atom(term()) :: atom() | nil
  def provider_atom(name) when is_atom(name), do: provider_atom(Atom.to_string(name))

  def provider_atom(name) when is_binary(name) do
    if name in provider_names(), do: String.to_existing_atom(name), else: nil
  end

  def provider_atom(_), do: nil

  # ---------------------------------------------------------------------------
  # Responses
  # ---------------------------------------------------------------------------

  @doc "Serialize a model response message plus the bits the UI shows separately."
  @spec serialize_response(struct() | nil) :: map()
  def serialize_response(nil), do: %{}

  def serialize_response(message) do
    %{
      "message" => serialize_message(message),
      "content" => text_of(message),
      "status" => message |> Map.get(:status) |> to_string_or_nil(),
      "tool_calls" => serialize_tool_calls(Map.get(message, :tool_calls))
    }
  end

  @doc """
  The plain text of a message, a content part, or a list of either.

  The one implementation of "what was said" in this adapter.
  An adapter's `text_of/1` delegates here, because a run's answer
  and the trace of that same run disagreeing about what the model said is a
  bug that is very hard to see and very easy to create.

  A reasoning model's thinking is not its answer, so thinking parts read as
  nothing. Parts are joined by line: two text parts are two things the model
  said, not one word split in half.

  A tool that answers with structured data reads as that data, encoded. It used
  to read as nothing, which meant the transcript — the screen somebody debugging
  a run actually looks at — showed an empty result for every tool in the seeded
  catalog, because all of them answer with a map.
  """
  @spec text_of(term()) :: String.t()
  def text_of(nil), do: ""
  def text_of(text) when is_binary(text), do: text
  def text_of(%{type: :thinking}), do: ""
  def text_of(%{content: content}), do: text_of(content)

  def text_of(parts) when is_list(parts),
    do: parts |> Enum.map(&text_of/1) |> Enum.reject(&(&1 == "")) |> Enum.join("\n")

  def text_of(%_struct{}), do: ""

  def text_of(term) when is_map(term) or is_list(term) do
    case Jason.encode(term) do
      {:ok, json} -> json
      {:error, _reason} -> inspect(term)
    end
  end

  def text_of(term) when is_number(term) or is_boolean(term) or is_atom(term),
    do: to_string(term)

  def text_of(_), do: ""

  @doc "Serialize token usage from a `%LangChain.TokenUsage{}`."
  @spec serialize_usage(struct() | nil) :: map()
  def serialize_usage(nil), do: %{}

  def serialize_usage(usage) do
    %{
      "input" => Map.get(usage, :input),
      "output" => Map.get(usage, :output)
    }
    |> Enum.reject(fn {_k, v} -> is_nil(v) end)
    |> Map.new()
  end

  # ---------------------------------------------------------------------------
  # Internal
  # ---------------------------------------------------------------------------

  defp serialize_tool_calls(nil), do: []
  defp serialize_tool_calls([]), do: []

  defp serialize_tool_calls(calls) when is_list(calls) do
    Enum.map(calls, fn call ->
      %{
        "call_id" => Map.get(call, :call_id),
        "name" => Map.get(call, :name),
        "arguments" => Map.get(call, :arguments),
        "status" => call |> Map.get(:status) |> to_string_or_nil()
      }
    end)
  end

  defp serialize_tool_calls(_), do: []

  defp grok_endpoint?(%{endpoint: endpoint}) when is_binary(endpoint),
    do: String.contains?(endpoint, "x.ai")

  defp grok_endpoint?(_), do: false

  # Older tools describe parameters as FunctionParam structs rather than a schema.
  defp schema_from_params(%{parameters: params}) when is_list(params) and params != [] do
    LangChain.FunctionParam.to_parameters_schema(params)
  rescue
    _ -> nil
  end

  defp schema_from_params(_), do: nil

  defp to_string_or_nil(nil), do: nil
  defp to_string_or_nil(value), do: to_string(value)
end
