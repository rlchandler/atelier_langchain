defmodule Atelier.Runtime.LangChain.Streaming do
  @moduledoc """
  What a chain does as it does it, turned into `:on_event` calls.

  A run that asks for a stream hands the runtime an `:on_event` function
  (`Atelier.Runtime`); this is where LangChain's callbacks become the neutral
  events `Atelier.Stream.Event` documents. It is the one place, for both
  adapters: the LangChain adapter adds `chain_callbacks/1` to the chain, and the
  Sagents adapter hands the same map to a middleware, because a Sagents agent is
  a LangChain chain underneath and one translation cannot disagree with itself.

  Every handler is defensive: a stream is best effort, and a listener that
  raises must never take the turn down.

  Internal. The public API is `Atelier`.
  """

  alias Atelier.Runtime.LangChain.Serializer
  alias LangChain.Message.ContentPart

  @doc "Chain callbacks that call `on_event`. `[]` when there is no `on_event`."
  @spec chain_callbacks(nil | (tuple() -> any())) :: [map()]
  def chain_callbacks(nil), do: []

  def chain_callbacks(on_event) when is_function(on_event, 1) do
    [
      %{
        on_llm_new_delta: fn _chain, deltas -> deltas(on_event, deltas) end,
        on_message_processed: fn _chain, message -> message(on_event, message) end,
        on_tool_call_identified: fn _chain, call, _function -> tool_call(on_event, call) end,
        on_tool_execution_completed: fn _chain, call, result ->
          tool_result(on_event, call, true, Map.get(result, :content))
        end,
        on_tool_execution_failed: fn _chain, call, error ->
          tool_result(on_event, call, false, error)
        end
      }
    ]
  end

  @doc """
  Model callbacks that call `on_event`, for a call that goes to the chat model
  directly rather than through a chain — a replay.
  """
  @spec model_callbacks(nil | (tuple() -> any())) :: [map()]
  def model_callbacks(nil), do: []

  def model_callbacks(on_event) when is_function(on_event, 1),
    do: [%{on_llm_new_delta: fn deltas -> deltas(on_event, deltas) end}]

  @doc """
  `opts` with the model asked to stream, when there is an `:on_event` to stream
  to and neither the call site (`:model_opts`) nor the definition's model spec
  said otherwise. "Do not stream" is a real answer and is kept.
  """
  @spec model_opts(keyword(), struct()) :: keyword()
  def model_opts(opts, definition) do
    model_opts = Keyword.get(opts, :model_opts, [])
    spec = Map.get(definition, :model) || %{}

    cond do
      is_nil(Keyword.get(opts, :on_event)) -> opts
      Keyword.has_key?(model_opts, :stream) -> opts
      Map.has_key?(spec, "stream") -> opts
      true -> Keyword.put(opts, :model_opts, Keyword.put(model_opts, :stream, true))
    end
  end

  @doc """
  A chat model with streaming callbacks attached, for a call made to it
  directly. Unchanged when there is no `on_event`.
  """
  @spec attach(struct(), nil | (tuple() -> any())) :: struct()
  def attach(model, nil), do: model

  def attach(model, on_event) do
    if Map.has_key?(model, :callbacks),
      do: %{model | callbacks: (model.callbacks || []) ++ model_callbacks(on_event)},
      else: model
  end

  @doc "Tell `on_event` about a whole assistant message."
  @spec message(nil | (tuple() -> any()), struct()) :: :ok
  def message(nil, _message), do: :ok

  def message(on_event, %{role: :assistant} = message) do
    safely(fn ->
      on_event.(
        {:message,
         %{
           "text" => Serializer.text_of(message.content),
           "usage" => usage(message)
         }}
      )
    end)
  end

  def message(on_event, messages) when is_list(messages),
    do: Enum.each(messages, &message(on_event, &1))

  def message(_on_event, _message), do: :ok

  ## Internal ------------------------------------------------------------------

  defp deltas(on_event, deltas) do
    safely(fn ->
      deltas
      |> List.wrap()
      |> Enum.flat_map(&parts/1)
      |> Enum.each(fn {type, text} -> on_event.({type, %{"text" => text}}) end)
    end)
  end

  defp parts(%{content: content}), do: content_parts(content)
  defp parts(_delta), do: []

  defp content_parts(nil), do: []
  defp content_parts(""), do: []
  defp content_parts(text) when is_binary(text), do: [{:delta, text}]

  defp content_parts(%ContentPart{type: :thinking, content: text}) when is_binary(text),
    do: [{:thinking, text}]

  defp content_parts(%ContentPart{type: :text, content: text})
       when is_binary(text) and text != "",
       do: [{:delta, text}]

  defp content_parts(parts) when is_list(parts), do: Enum.flat_map(parts, &content_parts/1)
  defp content_parts(_other), do: []

  defp tool_call(on_event, call) do
    safely(fn ->
      on_event.(
        {:tool_call,
         %{
           "name" => Map.get(call, :name),
           "call_id" => Map.get(call, :call_id),
           "arguments" => Map.get(call, :arguments)
         }}
      )
    end)
  end

  defp tool_result(on_event, call, ok?, content) do
    safely(fn ->
      on_event.(
        {:tool_result,
         %{
           "name" => Map.get(call, :name),
           "call_id" => Map.get(call, :call_id),
           "ok?" => ok?,
           "result" => result_text(content)
         }}
      )
    end)
  end

  defp result_text(content) when is_binary(content), do: content
  defp result_text(nil), do: nil

  defp result_text(content) do
    Serializer.text_of(content)
  rescue
    _ -> inspect(content)
  end

  defp usage(%{metadata: %{usage: usage}}) when not is_nil(usage),
    do: Serializer.serialize_usage(usage)

  defp usage(_message), do: nil

  defp safely(fun) do
    fun.()
    :ok
  rescue
    _ -> :ok
  catch
    _, _ -> :ok
  end
end
