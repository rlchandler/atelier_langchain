defmodule Atelier.Runtime.LangChain.Messages do
  @moduledoc """
  LangChain messages to the stored shape, and back.

  This used to be one call into `Sagents.Persistence.StateSerializer`, which
  meant the neutral message format in `Atelier.Traces.Payload` was really
  "whatever Sagents writes into its own state rows". A second adapter is what
  makes that visible: LangChain has no state serializer, so the format had to
  become something this package owns.

  The shapes are unchanged — a trace written before this still reads, and a
  message written here still restores through Sagents — because the format was
  always the right one. What moved is who is responsible for it.

  ## The shape

      %{
        "role" => "assistant",
        "content" => "text" | [%{"type" => "text", "content" => "…"}],
        "status" => "complete",
        "tool_calls" => [%{"call_id" =>, "name" =>, "arguments" =>, …}],
        "tool_results" => [%{"tool_call_id" =>, "name" =>, "content" =>, …}]
      }

  Keys whose value is nil or empty are left out rather than stored as null, so a
  simple message is a small row and a reader can tell "no tool calls" from "a
  tool call with nothing in it".

  Internal. The public API is `Atelier`.
  """

  alias LangChain.Message
  alias LangChain.Message.ContentPart
  alias LangChain.Message.ToolCall
  alias LangChain.Message.ToolResult

  @doc "Every message as a JSON-safe map."
  @spec serialize([struct()]) :: [map()]
  def serialize(messages) when is_list(messages), do: Enum.map(messages, &serialize_one/1)
  def serialize(_messages), do: []

  @doc "One message as a JSON-safe map, or nil."
  @spec serialize_one(struct() | nil) :: map() | nil
  def serialize_one(nil), do: nil

  def serialize_one(%Message{} = message) do
    %{
      "role" => to_string(message.role),
      "content" => content(message.content),
      "status" => optional_string(message.status),
      "name" => message.name,
      "index" => message.index,
      "tool_calls" => list(message.tool_calls, &tool_call/1),
      "tool_results" => list(message.tool_results, &tool_result/1)
    }
    |> prune()
  end

  def serialize_one(_other), do: nil

  @doc """
  Messages back as LangChain structs.

  A message that cannot be rebuilt is dropped rather than raising: these come
  out of a trace, and a trace is evidence written by an older version of this
  code. Losing one message from a replay beats failing the replay.
  """
  @spec deserialize([map()]) :: [struct()]
  def deserialize(messages) when is_list(messages),
    do: Enum.flat_map(messages, &deserialize_one/1)

  def deserialize(_messages), do: []

  defp deserialize_one(%{} = data) do
    attrs =
      %{
        role: role(data["role"]),
        content: rebuild_content(data["content"]),
        status: status(data["status"]),
        name: data["name"],
        index: data["index"],
        tool_calls: Enum.map(List.wrap(data["tool_calls"]), &rebuild_tool_call/1),
        tool_results: Enum.map(List.wrap(data["tool_results"]), &rebuild_tool_result/1)
      }
      |> Map.reject(fn {_key, value} -> is_nil(value) or value == [] end)

    case Message.new(attrs) do
      {:ok, message} -> [message]
      {:error, _changeset} -> []
    end
  rescue
    # A role or status this build has no atom for, most likely: a trace from a
    # newer version read by an older one.
    _error -> []
  end

  defp deserialize_one(_other), do: []

  ## Content ------------------------------------------------------------------

  defp content(nil), do: nil
  defp content(text) when is_binary(text), do: text
  defp content(parts) when is_list(parts), do: Enum.map(parts, &part/1)
  defp content(other), do: inspect(other)

  defp part(%ContentPart{} = part) do
    %{
      "type" => to_string(part.type),
      "content" => part.content,
      "options" => options(part.options)
    }
    |> prune()
  end

  defp part(text) when is_binary(text), do: %{"type" => "text", "content" => text}
  defp part(other), do: %{"type" => "text", "content" => inspect(other)}

  defp rebuild_content(text) when is_binary(text), do: text
  defp rebuild_content(parts) when is_list(parts), do: Enum.map(parts, &rebuild_part/1)
  defp rebuild_content(_other), do: nil

  defp rebuild_part(%{"content" => content} = part) do
    ContentPart.new!(%{
      type: part_type(part["type"]),
      content: content,
      options: rebuild_options(part["options"])
    })
  end

  defp rebuild_part(text) when is_binary(text), do: ContentPart.text!(text)

  # An unknown part type is read as text rather than raising. A part this build
  # does not know about is still something a person can look at.
  defp part_type(type) when is_binary(type) do
    String.to_existing_atom(type)
  rescue
    ArgumentError -> :text
  end

  defp part_type(_type), do: :text

  ## Tool traffic -------------------------------------------------------------

  defp tool_call(%ToolCall{} = call) do
    %{
      "call_id" => call.call_id,
      "type" => to_string(call.type),
      "name" => call.name,
      "arguments" => arguments(call.arguments),
      "status" => to_string(call.status),
      "display_text" => call.display_text,
      "metadata" => call.metadata
    }
    |> prune()
  end

  defp tool_call(other), do: %{"name" => Map.get(other, :name), "arguments" => %{}}

  # A streaming call's arguments arrive as a partial JSON string, and storing
  # that as-is is the honest record of what the model had said so far.
  defp arguments(nil), do: %{}
  defp arguments(map) when is_map(map), do: stringify(map)
  defp arguments(text) when is_binary(text), do: text
  defp arguments(other), do: inspect(other)

  defp rebuild_tool_call(%{} = data) do
    ToolCall.new!(%{
      call_id: data["call_id"],
      type: :function,
      name: data["name"],
      arguments: data["arguments"] || %{},
      status: status(data["status"]) || :complete,
      display_text: data["display_text"]
    })
  end

  defp tool_result(%ToolResult{} = result) do
    %{
      "type" => to_string(result.type),
      "tool_call_id" => result.tool_call_id,
      "name" => result.name,
      "content" => content(result.content),
      "is_error" => result.is_error,
      "is_interrupt" => result.is_interrupt
    }
    |> Enum.reject(fn {_key, value} -> is_nil(value) end)
    |> Map.new()
  end

  defp tool_result(other), do: %{"name" => Map.get(other, :name)}

  defp rebuild_tool_result(%{} = data) do
    ToolResult.new!(%{
      type: :function,
      tool_call_id: data["tool_call_id"],
      name: data["name"],
      content: rebuild_content(data["content"]),
      is_error: data["is_error"] || false,
      is_interrupt: data["is_interrupt"] || false
    })
  end

  ## Shared -------------------------------------------------------------------

  defp role(value) when is_binary(value) do
    String.to_existing_atom(value)
  rescue
    ArgumentError -> :user
  end

  defp role(_value), do: :user

  defp status(value) when is_binary(value) do
    String.to_existing_atom(value)
  rescue
    ArgumentError -> nil
  end

  defp status(_value), do: nil

  defp optional_string(nil), do: nil
  defp optional_string(value), do: to_string(value)

  defp list(nil, _fun), do: []
  defp list([], _fun), do: []
  defp list(items, fun) when is_list(items), do: Enum.map(items, fun)
  defp list(_items, _fun), do: []

  defp options(options) when is_list(options) and options != [] do
    if Keyword.keyword?(options), do: stringify(Map.new(options)), else: options
  end

  defp options(options) when is_map(options) and map_size(options) > 0, do: stringify(options)
  defp options(_options), do: %{}

  defp rebuild_options(options) when is_map(options) and map_size(options) > 0 do
    Enum.map(options, fn {key, value} -> {String.to_atom(key), value} end)
  end

  defp rebuild_options(_options), do: []

  # Nil and empty are absent, not stored. A row of nulls is a row that has to be
  # read carefully; a small row reads itself.
  defp prune(map) do
    map
    |> Enum.reject(fn {_key, value} -> is_nil(value) or value == [] or value == %{} end)
    |> Map.new()
  end

  defp stringify(map), do: Map.new(map, fn {key, value} -> {to_string(key), value} end)
end
